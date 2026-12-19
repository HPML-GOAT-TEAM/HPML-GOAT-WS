import { DurableObject } from "cloudflare:workers";
import { AzureMock, AzureRest, type Azure, type MockVm, type PowerState } from "./azure";
import { config, type Config, type Env } from "./config";

const MIN = 60_000;
const HOUR = 60 * MIN;
const HEARTBEAT_EVERY = 5 * MIN; // matches the systemd timer on the VM
const HEARTBEAT_FRESH = 3 * HEARTBEAT_EVERY;
const LEASE_WARNING = 15 * MIN;
const OUTSIDE = "outside the app";

export interface Heartbeat {
  gpus: { index: number; util: number; memUsedMiB: number; memTotalMiB: number }[];
  users: string[]; // logged-in Linux users
  procs: { user: string; gpu: number; memMiB: number }[]; // GPU processes
}

interface Pending {
  action: "start" | "deallocate";
  by: string;
  reason: string;
  at: number;
  op: string | null; // Azure async operation URL
}

interface State {
  power: PowerState;
  powerAt: number;
  intervalId: number | null; // open billing interval (VM not deallocated)
  intervalStart: number | null;
  holder: string | null; // whoever started or last extended; running time is charged to them
  leaseUntil: number | null;
  lastAccrual: number | null;
  lastActiveAt: number | null;
  heartbeat: (Heartbeat & { at: number }) | null;
  pending: Pending | null;
  cost: { usd: number; currency: string; at: number } | null;
  costError: string | null;
  error: string | null;
}

const fresh = (): State => ({
  power: "unknown",
  powerAt: 0,
  intervalId: null,
  intervalStart: null,
  holder: null,
  leaseUntil: null,
  lastAccrual: null,
  lastActiveAt: null,
  heartbeat: null,
  pending: null,
  cost: null,
  costError: null,
  error: null,
});

export type Result = { ok: true } | { ok: false; error: string };
const fail = (error: string): Result => ({ ok: false, error });
const errMsg = (e: unknown) => (e instanceof Error ? e.message : String(e));
const clock = (t: number) => new Date(t).toISOString().slice(11, 16) + " UTC";

export class GpuInfra extends DurableObject<Env> {
  private sql: SqlStorage;
  private cfg: Config;
  private azure: Azure;
  private chain: Promise<unknown> = Promise.resolve();

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    this.sql = ctx.storage.sql;
    this.cfg = config(env);
    this.sql.exec(`
      CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS intervals (
        id INTEGER PRIMARY KEY, started_at INTEGER NOT NULL, ended_at INTEGER,
        started_by TEXT NOT NULL, stopped_by TEXT, stop_reason TEXT);
      CREATE TABLE IF NOT EXISTS billed (day TEXT, who TEXT, seconds REAL NOT NULL, PRIMARY KEY (day, who));
      CREATE TABLE IF NOT EXISTS usage (day TEXT, who TEXT, kind TEXT, seconds REAL NOT NULL, PRIMARY KEY (day, who, kind));
      CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, at INTEGER NOT NULL, who TEXT NOT NULL, what TEXT NOT NULL);
    `);
    this.azure =
      env.AZURE_MOCK === "1"
        ? new AzureMock(
            () => this.kvGet<MockVm>("mock") ?? { power: "deallocated", target: null, at: 0 },
            (m) => this.kvPut("mock", m),
            Number(env.MOCK_TRANSITION_SECONDS ?? 8) * 1000,
            env.MOCK_FAIL_START === "1",
          )
        : new AzureRest(env);
  }

  // ---------- storage helpers ----------

  private kvGet<T>(k: string): T | null {
    const row = this.sql.exec<{ v: string }>("SELECT v FROM kv WHERE k = ?", k).toArray()[0];
    return row ? (JSON.parse(row.v) as T) : null;
  }
  private kvPut(k: string, v: unknown) {
    this.sql.exec("INSERT INTO kv (k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v", k, JSON.stringify(v));
  }
  private load(): State {
    return { ...fresh(), ...(this.kvGet<State>("state") ?? {}) };
  }
  private save(s: State) {
    this.kvPut("state", s);
  }
  private event(who: string, what: string) {
    this.sql.exec("INSERT INTO events (at, who, what) VALUES (?, ?, ?)", Date.now(), who, what);
  }

  /** Runs mutations one at a time (outbound Azure calls would otherwise let requests interleave). */
  private serial<T>(fn: () => Promise<T>): Promise<T> {
    const p = this.chain.then(fn, fn);
    this.chain = p.catch(() => {});
    return p;
  }

  // ---------- billing ----------

  /** Charges time since the last accrual to the current holder. */
  private accrue(s: State, now = Date.now()) {
    if (s.intervalId !== null && s.lastAccrual !== null) {
      const secs = Math.max(0, (now - s.lastAccrual) / 1000);
      const day = new Date(now).toISOString().slice(0, 10);
      this.sql.exec(
        "INSERT INTO billed (day, who, seconds) VALUES (?, ?, ?) ON CONFLICT(day, who) DO UPDATE SET seconds = seconds + excluded.seconds",
        day,
        s.holder ?? OUTSIDE,
        secs,
      );
    }
    s.lastAccrual = s.intervalId !== null ? now : null;
  }

  private budget(s: State) {
    const secs = this.sql
      .exec<{ s: number | null }>("SELECT SUM(seconds) AS s FROM billed WHERE day >= ?", this.cfg.budgetStart)
      .one().s ?? 0;
    const estimate = (secs / 3600) * this.cfg.rate;
    const actual = s.cost?.usd ?? null;
    // Azure's numbers lag 8-24 h but include disks; our estimate is live but compute-only. Use the larger.
    const spent = Math.max(estimate, actual ?? 0);
    const remaining = this.cfg.budget - spent;
    return {
      budget: this.cfg.budget,
      estimate,
      actual,
      actualAt: s.cost?.at ?? null,
      actualError: s.costError,
      spent,
      remaining,
      hoursLeft: Math.max(0, remaining / this.cfg.rate),
    };
  }

  private openInterval(s: State, by: string, now: number) {
    s.intervalId = Number(
      this.sql
        .exec<{ id: number }>("INSERT INTO intervals (started_at, started_by) VALUES (?, ?) RETURNING id", now, by)
        .one().id,
    );
    s.intervalStart = now;
    s.lastAccrual = now;
    s.lastActiveAt = now; // grace period before idle shutdown
    s.heartbeat = null;
  }

  private closeInterval(s: State, by: string, reason: string, now: number) {
    this.accrue(s, now);
    if (s.intervalId !== null)
      this.sql.exec(
        "UPDATE intervals SET ended_at = ?, stopped_by = ?, stop_reason = ? WHERE id = ?",
        now,
        by,
        reason,
        s.intervalId,
      );
    s.intervalId = null;
    s.intervalStart = null;
    s.lastAccrual = null;
    s.holder = null;
    s.leaseUntil = null;
    s.pending = null;
  }

  // ---------- the control loop ----------

  /** Returns true if Azure accepted the request. */
  private async requestDeallocate(s: State, by: string, reason: string): Promise<boolean> {
    try {
      const op = await this.azure.deallocate();
      s.pending = { action: "deallocate", by, reason, at: Date.now(), op };
      s.error = null;
      this.event(by, by === "gpu-infra" ? `Stopping the VM because ${reason}.` : "Stopped the VM.");
      return true;
    } catch (e) {
      s.error = `Azure didn't accept the stop request: ${errMsg(e)}`;
      return false;
    }
  }

  /** Reads the VM's real state from Azure and reconciles ours with it. */
  private async observe(s: State) {
    const now = Date.now();

    if (s.pending?.op) {
      try {
        const st = await this.azure.op(s.pending.op);
        if (st.done && st.failed && s.pending.action === "start") {
          const msg = /AllocationFailed|ZonalAllocationFailed|OverconstrainedAllocation/.test(st.failed)
            ? "Azure has no free A100s in this region right now. Try again in a few minutes."
            : `Azure couldn't start the VM: ${st.failed}`;
          this.event("Azure", msg);
          this.closeInterval(s, "Azure", "start failed", now);
          s.error = msg;
          return;
        }
        if (st.done && st.failed) s.error = `Azure reported a problem stopping the VM: ${st.failed}`;
        if (st.done && s.pending) s.pending.op = null;
      } catch {
        // Some roles can't read operation status. Fall back to watching the power state.
        if (s.pending) s.pending.op = null;
      }
    }

    let power: PowerState;
    try {
      power = await this.azure.power();
    } catch (e) {
      s.error = `Couldn't read the VM state from Azure: ${errMsg(e)}`;
      return;
    }
    s.power = power;
    s.powerAt = now;
    if (s.error?.startsWith("Couldn't read")) s.error = null;

    if (power === "deallocated") {
      // Azure can report "deallocated" for a moment right after we ask it to start.
      if (s.pending?.action === "start" && (s.pending.op || now - s.pending.at < 3 * MIN)) return;
      if (s.pending?.action === "start") {
        s.error = "Azure couldn't start the VM, most often because it has no free A100s in this region. Try again in a few minutes.";
        this.event("Azure", s.error);
        this.closeInterval(s, "Azure", "start failed", now);
        return;
      }
      if (s.intervalId !== null) {
        const by = s.pending?.action === "deallocate" ? s.pending.by : OUTSIDE;
        const reason = s.pending?.action === "deallocate" ? s.pending.reason : "deallocated in Azure";
        this.closeInterval(s, by, reason, now);
        this.event(by, "The VM is off.");
      }
      s.pending = null;
      return;
    }

    if (power !== "unknown" && s.intervalId === null) {
      // Someone started it from the Azure portal or CLI: track it and give it a lease so it still gets stopped.
      this.openInterval(s, OUTSIDE, now);
      s.holder = OUTSIDE;
      s.leaseUntil = now + this.cfg.defaultLeaseH * HOUR;
      this.event(OUTSIDE, `The VM was started outside the app. It gets a ${this.cfg.defaultLeaseH} h lease.`);
    }
    if (s.pending?.action === "start" && power === "running") s.pending = null;
    if (s.pending?.action === "deallocate" && !s.pending.op && power === "running" && now - s.pending.at > 5 * MIN) {
      // The stop didn't take. Ask again.
      const { by, reason } = s.pending;
      s.pending = null;
      await this.requestDeallocate(s, by, reason);
    }
  }

  /** Stops the VM when the lease is over, it's idle, or the money is gone. */
  private async enforce(s: State): Promise<unknown> {
    if (s.intervalId === null || s.pending?.action === "deallocate") return;
    const now = Date.now();

    if (s.power === "stopped")
      return this.requestDeallocate(s, "gpu-infra", "it was shut down from inside but not deallocated, so Azure kept billing");
    if (this.budget(s).remaining <= 0) return this.requestDeallocate(s, "gpu-infra", "the budget is used up");
    if (s.leaseUntil !== null && now >= s.leaseUntil)
      return this.requestDeallocate(s, "gpu-infra", `${s.holder ? s.holder.split("@")[0] + "'s" : "the"} lease ended`);

    const hb = s.heartbeat;
    if (
      s.power === "running" &&
      hb &&
      now - hb.at < HEARTBEAT_FRESH && // only trust idleness we can actually see
      s.lastActiveAt !== null &&
      now - s.lastActiveAt >= this.cfg.idleMs
    )
      return this.requestDeallocate(
        s,
        "gpu-infra",
        `no GPU work or logins for ${Math.round((now - s.lastActiveAt) / MIN)} minutes`,
      );
  }

  private async schedule(s: State) {
    if (s.intervalId !== null || s.pending) {
      const soon = s.pending ? Math.min(this.cfg.tickMs, 15_000) : this.cfg.tickMs;
      await this.ctx.storage.setAlarm(Date.now() + soon);
    } else await this.ctx.storage.deleteAlarm();
  }

  private tick() {
    return this.serial(async () => {
      const s = this.load();
      this.accrue(s);
      await this.observe(s);
      await this.enforce(s);
      this.save(s);
      await this.schedule(s);
    });
  }

  async alarm() {
    await this.tick();
  }

  /** Cron safety net: catches VMs started outside the app while no alarm was running. */
  async sweep() {
    await this.tick();
  }

  async refreshCost() {
    await this.serial(async () => {
      const s = this.load();
      try {
        const c = await this.azure.cost(this.cfg.budgetStart);
        s.cost = { ...c, at: Date.now() };
        s.costError = null;
      } catch (e) {
        s.costError = errMsg(e);
      }
      this.save(s);
    });
  }

  /** Local testing only: pretend someone started the VM from the Azure portal. */
  async mockOutsideStart() {
    if (this.env.AZURE_MOCK !== "1") return;
    this.kvPut("mock", { power: "running", target: null, at: 0 } satisfies MockVm);
  }

  // ---------- actions from the web app ----------

  start(user: string, hours: number): Promise<Result> {
    return this.serial(async () => {
      const s = this.load();
      this.accrue(s);
      if (s.pending?.action === "deallocate") return fail("The VM is still shutting down. Start it again once the VM is off.");
      if (s.intervalId !== null) return fail("The VM is already on. Add time to the lease instead.");
      const b = this.budget(s);
      if (b.hoursLeft < 0.25) return fail(`The budget is used up ($${b.spent.toFixed(0)} of $${b.budget}).`);

      const h = Math.min(Math.max(hours || this.cfg.defaultLeaseH, 0.5), this.cfg.maxLeaseH, b.hoursLeft);
      let op: string | null;
      try {
        op = await this.azure.start();
      } catch (e) {
        s.error = `Azure refused to start the VM: ${errMsg(e)}`;
        this.save(s);
        return fail(s.error);
      }
      const now = Date.now();
      this.openInterval(s, user, now);
      s.holder = user;
      s.leaseUntil = now + h * HOUR;
      s.pending = { action: "start", by: user, reason: "", at: now, op };
      s.error = null;
      this.event(user, `Started the VM with a ${+h.toFixed(2)} h lease.`);
      this.save(s);
      await this.schedule(s);
      return { ok: true };
    });
  }

  extend(user: string, hours: number): Promise<Result> {
    return this.serial(async () => {
      const s = this.load();
      if (s.intervalId === null) return fail("The VM is off. Start it instead.");
      if (s.pending?.action === "deallocate") return fail("The VM is already shutting down.");
      this.accrue(s); // time so far belongs to the previous holder
      const now = Date.now();
      const base = Math.max(s.leaseUntil ?? now, now);
      s.leaseUntil = Math.min(base + Math.max(hours, 0.25) * HOUR, now + this.cfg.maxLeaseH * HOUR);
      s.holder = user;
      const added = (s.leaseUntil - base) / HOUR;
      this.event(user, `Added ${+added.toFixed(2)} h to the lease${added < hours ? ` (the most allowed is ${this.cfg.maxLeaseH} h ahead)` : ""}.`);
      this.save(s);
      return { ok: true };
    });
  }

  stop(user: string): Promise<Result> {
    return this.serial(async () => {
      const s = this.load();
      if (s.intervalId === null && !s.pending) return fail("The VM is already off.");
      if (s.pending?.action === "deallocate") return fail("The VM is already shutting down.");
      this.accrue(s);
      const stopping = await this.requestDeallocate(s, user, `${user.split("@")[0]} stopped it`);
      this.save(s);
      await this.schedule(s);
      return stopping ? { ok: true } : fail(s.error ?? "Couldn't stop the VM.");
    });
  }

  // ---------- reports from the VM ----------

  heartbeat(raw: unknown): Promise<{ message: string | null; leaseUntil: number | null }> {
    return this.serial(async () => {
      const hb = cleanHeartbeat(raw);
      const s = this.load();
      this.accrue(s);
      const now = Date.now();
      const dt = s.heartbeat ? Math.min(Math.max(now - s.heartbeat.at, 0), 2 * HEARTBEAT_EVERY) : HEARTBEAT_EVERY;
      const day = new Date(now).toISOString().slice(0, 10);
      const add = (who: string, kind: string, ms: number) =>
        this.sql.exec(
          "INSERT INTO usage (day, who, kind, seconds) VALUES (?, ?, ?, ?) ON CONFLICT(day, who, kind) DO UPDATE SET seconds = seconds + excluded.seconds",
          day,
          who,
          kind,
          ms / 1000,
        );

      const gpusByUser = new Map<string, Set<number>>();
      for (const p of hb.procs) {
        if (!gpusByUser.has(p.user)) gpusByUser.set(p.user, new Set());
        gpusByUser.get(p.user)!.add(p.gpu);
      }
      for (const [u, gpus] of gpusByUser) add(u, "gpu", dt * gpus.size); // GPU-seconds
      for (const u of hb.users) add(u, "login", dt);

      const busy = hb.gpus.some((g) => g.util >= this.cfg.activeUtil) || hb.procs.length > 0;
      if (busy || (this.cfg.loginsActive && hb.users.length > 0)) s.lastActiveAt = now;
      s.heartbeat = { ...hb, at: now };
      this.save(s);

      let message: string | null = null;
      if (s.pending?.action === "deallocate") message = `The GPU infra is shutting down now: ${s.pending.reason}.`;
      else if (s.leaseUntil !== null && s.leaseUntil - now <= LEASE_WARNING)
        message = `The GPU infra lease ends at ${clock(s.leaseUntil)} (in ${Math.max(0, Math.round((s.leaseUntil - now) / MIN))} min). Save your work or add time at ${this.cfg.publicUrl}`;
      return { message, leaseUntil: s.leaseUntil };
    });
  }

  // ---------- what the web page shows ----------

  async view(me: string) {
    // Page loads refresh the VM state if nobody has checked in the last minute.
    if (Date.now() - this.load().powerAt > MIN) await this.tick();
    const s = this.load();
    const now = Date.now();
    const rate = this.cfg.rate;
    const phase =
      s.pending?.action === "deallocate"
        ? "stopping"
        : s.intervalId === null
          ? "off"
          : s.power === "running"
            ? "on"
            : "starting";

    const people = this.sql
      .exec<{ who: string; s: number }>(
        "SELECT who, SUM(seconds) AS s FROM billed WHERE day >= ? GROUP BY who ORDER BY s DESC",
        this.cfg.budgetStart,
      )
      .toArray()
      .map((r) => ({ who: r.who, hours: r.s / 3600, usd: (r.s / 3600) * rate }));

    const linux = this.sql
      .exec<{ who: string; gpu: number; login: number }>(
        `SELECT who, SUM(CASE WHEN kind = 'gpu' THEN seconds ELSE 0 END) AS gpu,
                SUM(CASE WHEN kind = 'login' THEN seconds ELSE 0 END) AS login
         FROM usage WHERE day >= ? GROUP BY who ORDER BY gpu DESC, login DESC`,
        this.cfg.budgetStart,
      )
      .toArray()
      .map((r) => ({ user: r.who, gpuHours: r.gpu / 3600, loginHours: r.login / 3600 }));

    const sessions = this.sql
      .exec<{ started_at: number; ended_at: number | null; started_by: string; stopped_by: string | null; stop_reason: string | null }>(
        "SELECT started_at, ended_at, started_by, stopped_by, stop_reason FROM intervals ORDER BY id DESC LIMIT 15",
      )
      .toArray()
      .map((r) => {
        const hours = ((r.ended_at ?? now) - r.started_at) / HOUR;
        return {
          start: r.started_at,
          end: r.ended_at,
          startedBy: r.started_by,
          stoppedBy: r.stopped_by,
          reason: r.stop_reason,
          hours,
          usd: hours * rate,
        };
      });

    const history = this.sql
      .exec<{ at: number; who: string; what: string }>("SELECT at, who, what FROM events ORDER BY id DESC LIMIT 25")
      .toArray();

    return {
      me,
      now,
      label: this.cfg.label,
      rate,
      phase,
      power: s.power,
      powerAt: s.powerAt,
      holder: s.holder,
      leaseUntil: s.leaseUntil,
      sessionStart: s.intervalStart,
      sessionUsd: s.intervalStart ? ((now - s.intervalStart) / HOUR) * rate : 0,
      stopReason: s.pending?.action === "deallocate" ? s.pending.reason : null,
      error: s.error,
      heartbeat: s.heartbeat,
      lastActiveAt: s.lastActiveAt,
      budget: this.budget(s),
      people,
      linux,
      sessions,
      history,
      settings: {
        defaultLeaseH: this.cfg.defaultLeaseH,
        maxLeaseH: this.cfg.maxLeaseH,
        idleMin: this.cfg.idleMs / MIN,
        sshHost: this.cfg.sshHost,
        terminalUrl: this.cfg.terminalUrl,
      },
    };
  }
}

export type View = Awaited<ReturnType<GpuInfra["view"]>>;

const name = (v: unknown) => String(v ?? "").replace(/[^\w.@-]/g, "").slice(0, 32) || "?";
const n = (v: unknown) => (Number.isFinite(Number(v)) ? Number(v) : 0);

function cleanHeartbeat(raw: unknown): Heartbeat {
  const r = (raw ?? {}) as Record<string, unknown>;
  const arr = (v: unknown) => (Array.isArray(v) ? v.slice(0, 64) : []);
  return {
    gpus: arr(r.gpus).map((g: any) => ({
      index: n(g?.index),
      util: n(g?.util),
      memUsedMiB: n(g?.memUsedMiB),
      memTotalMiB: n(g?.memTotalMiB),
    })),
    users: [...new Set(arr(r.users).map(name))],
    procs: arr(r.procs).map((p: any) => ({ user: name(p?.user), gpu: n(p?.gpu), memMiB: n(p?.memMiB) })),
  };
}
