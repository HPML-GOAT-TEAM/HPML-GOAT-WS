import type { Env } from "./config";
import { clientAssertion } from "./oidc";

// Azure power states we care about. Compute is billed in every state except "deallocated".
export type PowerState =
  | "running"
  | "starting"
  | "stopping"
  | "stopped"
  | "deallocating"
  | "deallocated"
  | "unknown";

export interface OpStatus {
  done: boolean;
  failed?: string; // Azure error, e.g. "AllocationFailed: ..."
}

export interface Azure {
  power(): Promise<PowerState>;
  /** Returns a URL to poll for the result of the async operation (or null). */
  start(): Promise<string | null>;
  deallocate(): Promise<string | null>;
  op(url: string): Promise<OpStatus>;
  cost(fromDay: string): Promise<{ usd: number; currency: string }>;
}

const VM_API = "2024-07-01";
const COST_API = "2023-11-01";

/** Talks to Azure Resource Manager over plain REST with a service principal. */
export class AzureRest implements Azure {
  private token: { value: string; exp: number } | null = null;

  constructor(private env: Env) {}

  private get rgPath() {
    return `/subscriptions/${this.env.AZURE_SUBSCRIPTION_ID}/resourceGroups/${this.env.AZURE_RESOURCE_GROUP}`;
  }
  private get vmPath() {
    return `${this.rgPath}/providers/Microsoft.Compute/virtualMachines/${this.env.AZURE_VM_NAME}`;
  }

  private async bearer(): Promise<string> {
    if (this.token && this.token.exp > Date.now() + 60_000) return this.token.value;
    const res = await fetch(
      `https://login.microsoftonline.com/${this.env.AZURE_TENANT_ID}/oauth2/v2.0/token`,
      {
        method: "POST",
        headers: { "content-type": "application/x-www-form-urlencoded" },
        body: new URLSearchParams({
          grant_type: "client_credentials",
          client_id: this.env.AZURE_CLIENT_ID,
          scope: "https://management.azure.com/.default",
          ...(this.env.AZURE_CLIENT_SECRET
            ? { client_secret: this.env.AZURE_CLIENT_SECRET }
            : {
                client_assertion_type: "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
                client_assertion: await clientAssertion(this.env),
              }),
        }),
      },
    );
    const j = (await res.json()) as any;
    if (!res.ok) throw new Error(`Azure sign-in failed: ${j.error_description ?? j.error ?? res.status}`);
    this.token = { value: j.access_token, exp: Date.now() + Number(j.expires_in) * 1000 };
    return this.token.value;
  }

  private async call(method: string, url: string, body?: unknown): Promise<Response> {
    const full = url.startsWith("https://") ? url : `https://management.azure.com${url}`;
    const res = await fetch(full, {
      method,
      headers: {
        authorization: `Bearer ${await this.bearer()}`,
        ...(body ? { "content-type": "application/json" } : {}),
      },
      body: body ? JSON.stringify(body) : undefined,
    });
    if (!res.ok) {
      let msg = `${res.status}`;
      try {
        const j = (await res.json()) as any;
        if (j.error) msg = `${j.error.code}: ${j.error.message}`;
      } catch {}
      throw new Error(msg);
    }
    return res;
  }

  async power(): Promise<PowerState> {
    const res = await this.call("GET", `${this.vmPath}/instanceView?api-version=${VM_API}`);
    const j = (await res.json()) as any;
    const code: string | undefined = j.statuses?.find((s: any) => s.code?.startsWith("PowerState/"))?.code;
    return (code?.slice("PowerState/".length) as PowerState) ?? "unknown";
  }

  private async action(name: "start" | "deallocate") {
    const res = await this.call("POST", `${this.vmPath}/${name}?api-version=${VM_API}`);
    return res.headers.get("azure-asyncoperation") ?? res.headers.get("location");
  }
  start() {
    return this.action("start");
  }
  deallocate() {
    return this.action("deallocate");
  }

  async op(url: string): Promise<OpStatus> {
    const res = await this.call("GET", url);
    if (res.status === 202) return { done: false };
    const text = await res.text();
    if (!text) return { done: true };
    const j = JSON.parse(text);
    switch (j.status) {
      case "Succeeded":
        return { done: true };
      case "Failed":
      case "Canceled":
        return { done: true, failed: j.error ? `${j.error.code}: ${j.error.message}` : j.status };
      case undefined: // Location-style URL that returned 200 with the VM body
        return { done: true };
      default:
        return { done: false };
    }
  }

  async cost(fromDay: string) {
    const res = await this.call(
      "POST",
      `${this.rgPath}/providers/Microsoft.CostManagement/query?api-version=${COST_API}`,
      {
        type: "ActualCost",
        timeframe: "Custom",
        timePeriod: { from: `${fromDay}T00:00:00Z`, to: new Date().toISOString() },
        dataset: { granularity: "None", aggregation: { total: { name: "Cost", function: "Sum" } } },
      },
    );
    const j = (await res.json()) as any;
    const cols: { name: string }[] = j.properties?.columns ?? [];
    const row: unknown[] = j.properties?.rows?.[0] ?? [];
    const ci = cols.findIndex((c) => c.name === "Cost");
    const ki = cols.findIndex((c) => c.name === "Currency");
    return { usd: Number(row[ci] ?? 0), currency: String(row[ki] ?? "USD") };
  }
}

/** Fake Azure for local development: states change after MOCK_TRANSITION_SECONDS. */
export interface MockVm {
  power: PowerState;
  target: PowerState | null;
  at: number;
}

export class AzureMock implements Azure {
  constructor(
    private load: () => MockVm,
    private save: (m: MockVm) => void,
    private transitionMs: number,
    private failStart: boolean,
  ) {}

  private settle(): MockVm {
    const m = this.load();
    if (m.target && Date.now() >= m.at) {
      m.power = m.target;
      m.target = null;
      this.save(m);
    }
    return m;
  }

  async power() {
    return this.settle().power;
  }

  async start() {
    const m = this.settle();
    if (m.power === "running" || m.power === "starting") return null;
    const at = Date.now() + this.transitionMs;
    this.save({ power: "starting", target: this.failStart ? "deallocated" : "running", at });
    return `mock:start:${at}`;
  }

  async deallocate() {
    const m = this.settle();
    if (m.power === "deallocated") return null;
    const at = Date.now() + this.transitionMs;
    this.save({ power: "deallocating", target: "deallocated", at });
    return `mock:deallocate:${at}`;
  }

  async op(url: string): Promise<OpStatus> {
    this.settle();
    const [, kind, at] = url.split(":");
    if (Date.now() < Number(at)) return { done: false };
    if (kind === "start" && this.failStart)
      return {
        done: true,
        failed:
          "AllocationFailed: Allocation failed. We do not have sufficient capacity for the requested VM size in this region. (mock)",
      };
    return { done: true };
  }

  async cost() {
    return { usd: 12.34, currency: "USD" };
  }
}
