// One page. The server sends the shell; the script polls /api/state and renders.
export const page = () => /* html */ `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GPU infra</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wdth,wght@75..100,400..700&display=swap" rel="stylesheet">
<style>
  :root {
    --paper: #f3f5f4;
    --ink: #14212b;
    --muted: #5b6873;
    --rule: #d3d9dd;
    --lamp: #ffc21a;
    --alarm: #b3261e;
    --gap: clamp(16px, 3vw, 32px);
  }
  * { box-sizing: border-box; }
  html { background: var(--paper); color: var(--ink); }
  body {
    margin: 0;
    font: 400 16px/1.5 "Instrument Sans", system-ui, sans-serif;
    font-variant-numeric: tabular-nums;
  }
  .wrap { max-width: 1040px; margin: 0 auto; padding-inline: var(--gap); }
  header.top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; padding-block: 20px 14px; gap: 4px 16px; }
  header.top h1 { font-size: 18px; font-weight: 650; margin: 0; }
  header.top p { margin: 0; color: var(--muted); font-size: 14px; }

  /* The status band is the one loud thing: an on-air lamp for an expensive machine. */
  .band { border-block: 2px solid var(--ink); transition: background-color .4s; }
  .band[data-phase="on"] { background: var(--lamp); }
  .band[data-phase="starting"], .band[data-phase="stopping"] {
    background: repeating-linear-gradient(-45deg, var(--lamp) 0 14px, #ffd65c 14px 28px);
  }
  .band .wrap { padding-block: clamp(24px, 5vw, 48px); display: grid; gap: 18px; }
  .state {
    margin: 0;
    font-size: clamp(40px, 8vw, 84px);
    line-height: .95;
    font-weight: 650;
    font-stretch: 78%;
    letter-spacing: -.01em;
  }
  .state-detail { margin: 0; font-size: clamp(17px, 2vw, 20px); max-width: 60ch; }
  .meter { font-weight: 650; }
  .actions { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  button, select {
    font: inherit; font-weight: 600; font-size: 16px;
    border: 2px solid var(--ink); border-radius: 6px; padding: 10px 18px;
    background: var(--paper); color: var(--ink); cursor: pointer;
  }
  button.primary { background: var(--ink); color: var(--paper); }
  button.danger { border-color: var(--alarm); color: var(--alarm); background: transparent; }
  .band[data-phase="on"] button:not(.primary):not(.danger) { background: transparent; }
  button:disabled { opacity: .45; cursor: progress; }
  button:focus-visible, select:focus-visible, a:focus-visible { outline: 3px solid var(--ink); outline-offset: 3px; }
  select { padding-right: 10px; }
  .error { color: var(--alarm); font-weight: 600; margin: 0; }
  .band .error { background: var(--paper); padding: 8px 12px; border-left: 4px solid var(--alarm); max-width: 70ch; }

  main { padding-block: 40px 64px; display: grid; grid-template-columns: minmax(0, 1fr); gap: 48px; }
  .split { display: grid; grid-template-columns: minmax(0, 1.3fr) minmax(0, 1fr); gap: 48px; }
  @media (max-width: 760px) { .split { grid-template-columns: minmax(0, 1fr); } }
  h2 { font-size: 22px; font-weight: 650; font-stretch: 85%; margin: 0 0 4px; }
  .note { color: var(--muted); margin: 0 0 16px; font-size: 15px; max-width: 65ch; }

  .gpus { display: grid; grid-template-columns: repeat(8, 1fr); gap: 8px; align-items: end; }
  .gpu { display: grid; gap: 6px; text-align: center; font-size: 13px; color: var(--muted); }
  .gpu .tube { height: 120px; border: 2px solid var(--ink); border-radius: 4px; position: relative; overflow: hidden; background: #fff; }
  .gpu .fill { position: absolute; inset: auto 0 0 0; background: var(--ink); transition: height .6s; }
  .gpu .mem { position: absolute; left: 0; right: 0; border-top: 2px dashed var(--lamp); }
  .gpu b { color: var(--ink); font-weight: 600; font-size: 15px; }
  .people-now { margin: 14px 0 0; }

  .gauge { height: 18px; border: 2px solid var(--ink); border-radius: 4px; background: #fff; position: relative; overflow: hidden; margin: 12px 0; }
  .gauge .fill { position: absolute; inset: 0 auto 0 0; background: var(--ink); }
  .gauge.low .fill { background: var(--alarm); }
  .big { font-size: 34px; font-weight: 650; font-stretch: 80%; margin: 0; line-height: 1.1; }
  .budget p { margin: 0 0 6px; }

  table { width: 100%; border-collapse: collapse; font-size: 15px; }
  th { text-align: left; font-weight: 600; color: var(--muted); padding: 6px 12px 6px 0; border-bottom: 2px solid var(--ink); }
  td { padding: 8px 12px 8px 0; border-bottom: 1px solid var(--rule); vertical-align: top; }
  td.num, th.num { text-align: right; }
  .tables { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 48px; }
  @media (max-width: 760px) { .tables { grid-template-columns: minmax(0, 1fr); } }
  .scroll { overflow-x: auto; }
  .scroll table { min-width: 640px; }

  ol.log { list-style: none; margin: 0; padding: 0; font-size: 15px; }
  ol.log li.empty { display: block; }
  ol.log li { display: grid; grid-template-columns: 8.5em 1fr; gap: 12px; padding: 6px 0; border-bottom: 1px solid var(--rule); }
  ol.log time { color: var(--muted); }

  pre { background: var(--ink); color: var(--paper); padding: 16px; border-radius: 6px; overflow-x: auto; font-size: 14px; line-height: 1.45; margin: 8px 0 0; }
  a { color: var(--ink); text-underline-offset: 3px; }
  .empty { color: var(--muted); margin: 0; }
  @media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
</head>
<body>
<header class="wrap top">
  <h1>GPU infra <span id="label" style="font-weight:400;color:var(--muted)"></span></h1>
  <p id="me"></p>
</header>

<section class="band" id="band" data-phase="off" aria-live="polite">
  <div class="wrap">
    <p class="state" id="state">Checking the VM</p>
    <p class="state-detail" id="detail"></p>
    <p class="error" id="error" hidden></p>
    <div class="actions" id="actions"></div>
  </div>
</section>

<main class="wrap">
  <div class="split">
    <section>
      <h2>Right now</h2>
      <p class="note" id="hb-note"></p>
      <div class="gpus" id="gpus"></div>
      <p class="people-now" id="people-now"></p>
    </section>
    <section class="budget">
      <h2>Budget</h2>
      <p class="note" id="budget-note"></p>
      <p class="big" id="spent"></p>
      <div class="gauge" id="gauge"><div class="fill"></div></div>
      <p id="left"></p>
      <p class="note" id="actual"></p>
    </section>
  </div>

  <section>
    <h2>Who used it</h2>
    <p class="note">Running time is charged to whoever started the VM or last added time. GPU time comes from the VM itself, by Linux account.</p>
    <div class="tables">
      <table id="people"></table>
      <table id="linux"></table>
    </div>
  </section>

  <section>
    <h2>Sessions</h2>
    <div class="scroll"><table id="sessions"></table></div>
  </section>

  <section>
    <h2>Activity</h2>
    <ol class="log" id="log"></ol>
  </section>

  <section>
    <h2>Connect</h2>
    <p class="note" id="connect-note"></p>
    <pre id="ssh"></pre>
  </section>
</main>

<script>
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const money = (n) => "$" + Number(n).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const money0 = (n) => "$" + Math.round(n).toLocaleString("en-US");
const hrs = (h) => h < 1 ? Math.round(h * 60) + " min" : h.toFixed(1) + " h";
const time = (t) => new Date(t).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
const when = (t) => new Date(t).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
const short = (who) => who && who.includes("@") ? who.split("@")[0] : who;
function span(ms) {
  const m = Math.max(0, Math.round(ms / 60000));
  if (m < 60) return m + " min";
  return Math.floor(m / 60) + " h " + String(m % 60).padStart(2, "0") + " min";
}

let v = null, skew = 0, busy = false;

async function load() {
  try {
    const r = await fetch("/api/state");
    if (!r.ok) throw new Error(await r.text());
    v = await r.json();
    skew = Date.now() - v.now;
    render();
  } catch (e) {
    $("error").hidden = false;
    $("error").textContent = "Couldn't reach the control app: " + e.message;
  }
}

async function act(path, body, confirmText) {
  if (confirmText && !confirm(confirmText)) return;
  busy = true; render();
  try {
    const r = await fetch(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body || {}) });
    const j = await r.json();
    if (!j.ok) alert(j.error);
  } finally {
    busy = false;
    await load();
  }
}

function hoursSelect(def, max) {
  const opts = [1, 2, 4, 8, 12].filter((h) => h <= max);
  if (!opts.includes(def)) opts.push(def);
  opts.sort((a, b) => a - b);
  return '<select id="hours" aria-label="Lease length">' +
    opts.map((h) => '<option value="' + h + '"' + (h === def ? " selected" : "") + ">for " + h + (h === 1 ? " hour" : " hours") + "</option>").join("") +
    "</select>";
}

function renderBand() {
  const now = Date.now() - skew;
  const s = v.settings;
  $("band").dataset.phase = v.phase;
  const holder = esc(short(v.holder));
  const others = (v.heartbeat?.procs || []).map((p) => p.user);
  const dis = busy ? " disabled" : "";
  let state, detail, actions = "";

  if (v.phase === "off") {
    state = "Off";
    detail = "Nobody is using it and it costs nothing. Starting takes about 3 to 5 minutes, and it stops itself when the lease ends or after " + s.idleMin + " minutes with no GPU work and nobody logged in.";
    actions = hoursSelect(s.defaultLeaseH, Math.min(s.maxLeaseH, Math.floor(v.budget.hoursLeft) || 0)) +
      '<button class="primary" id="start"' + dis + ">Start the VM</button>";
  } else if (v.phase === "starting") {
    state = "Starting";
    detail = "Started by " + holder + ". Azure is getting the machine ready, which takes about 3 to 5 minutes. Billing has begun.";
    actions = '<button class="danger" id="stop"' + dis + ">Stop the VM</button>";
  } else if (v.phase === "on") {
    const left = v.leaseUntil - now;
    state = "On until " + time(v.leaseUntil);
    detail = holder + " has it, " + span(left) + " left. This session has cost " +
      '<span class="meter">' + money(((now - v.sessionStart) / 3600000) * v.rate) + "</span> so far.";
    actions = '<button class="primary" data-add="1"' + dis + ">Add 1 hour</button>" +
      '<button data-add="4"' + dis + ">Add 4 hours</button>" +
      '<button class="danger" id="stop"' + dis + ">Stop the VM</button>";
  } else {
    state = "Stopping";
    detail = "Shutting down because " + esc(v.stopReason) + ". Billing ends once Azure finishes, usually within 2 minutes.";
  }
  $("state").textContent = state;
  $("detail").innerHTML = detail;
  $("error").hidden = !v.error;
  $("error").textContent = v.error || "";
  // Rebuild buttons only when they change, so a picked lease length survives the 10 s refresh.
  if ($("actions").dataset.html === actions) return;
  $("actions").dataset.html = actions;
  $("actions").innerHTML = actions;

  $("start")?.addEventListener("click", () => act("/api/start", { hours: Number($("hours").value) }));
  $("stop")?.addEventListener("click", () => {
    const users = [...new Set(others)].filter((u) => u !== short(v.me));
    act("/api/stop", {}, users.length
      ? "These people have work on the GPUs: " + users.join(", ") + ". Stop the VM anyway?"
      : "Stop the VM? Anything not saved to the data disk is lost.");
  });
  document.querySelectorAll("[data-add]").forEach((b) =>
    b.addEventListener("click", () => act("/api/extend", { hours: Number(b.dataset.add) })));
}

function renderNow() {
  const hb = v.heartbeat;
  const now = Date.now() - skew;
  if (!hb) {
    $("hb-note").textContent = v.phase === "off"
      ? "The VM reports its GPUs and logins every 5 minutes while it's on."
      : "No report from the VM yet. The first one arrives a few minutes after it boots.";
    $("gpus").innerHTML = "";
    $("people-now").textContent = "";
    return;
  }
  const stale = now - hb.at > 15 * 60000;
  $("hb-note").textContent = "Reported " + span(now - hb.at) + " ago" + (stale ? ". That's late: the VM may be off or its reporter may have stopped." : ".");
  const gpus = hb.gpus.length ? hb.gpus : [];
  $("gpus").innerHTML = gpus.map((g) => {
    const mem = g.memTotalMiB ? (g.memUsedMiB / g.memTotalMiB) * 100 : 0;
    return '<div class="gpu" title="GPU ' + g.index + ": " + g.util + "% busy, " + Math.round(g.memUsedMiB / 1024) + " of " + Math.round(g.memTotalMiB / 1024) + ' GB memory">' +
      '<div class="tube"><div class="fill" style="height:' + g.util + '%"></div><div class="mem" style="bottom:' + mem + '%"></div></div>' +
      "<b>" + g.util + "%</b><span>GPU " + g.index + "</span></div>";
  }).join("");
  const byUser = {};
  for (const p of hb.procs) (byUser[p.user] ||= new Set()).add(p.gpu);
  const working = Object.entries(byUser).map(([u, g]) => esc(u) + " on " + g.size + (g.size === 1 ? " GPU" : " GPUs"));
  const idle = hb.users.filter((u) => !byUser[u]).map(esc);
  const parts = [];
  if (working.length) parts.push("Running work: " + working.join(", ") + ".");
  if (idle.length) parts.push("Logged in: " + idle.join(", ") + ".");
  if (!parts.length) parts.push("Nobody is logged in and the GPUs are idle. It stops itself after " + v.settings.idleMin + " minutes like this.");
  $("people-now").innerHTML = parts.join(" ") + ' <span style="color:var(--muted)">Bars show how busy each GPU is; the dashed line is memory in use.</span>';
}

function renderBudget() {
  const b = v.budget;
  const now = Date.now() - skew;
  const live = v.sessionStart ? ((now - v.sessionStart) / 3600000) * v.rate - v.sessionUsd : 0;
  const spent = b.spent + Math.max(0, live);
  const pct = Math.min(100, (spent / b.budget) * 100);
  $("budget-note").textContent = "Charged at " + money(v.rate) + " an hour while the VM is on.";
  $("spent").textContent = money0(spent) + " of " + money0(b.budget) + " used";
  $("gauge").querySelector(".fill").style.width = pct + "%";
  $("gauge").classList.toggle("low", b.hoursLeft < 10);
  $("left").textContent = b.remaining > 0
    ? "About " + Math.floor(b.hoursLeft) + " hours of running left."
    : "The budget is used up. The VM will not start until the budget is raised.";
  $("actual").textContent = b.actualError
    ? "Azure's own cost report isn't available: " + b.actualError
    : b.actual !== null
      ? "Azure's bill so far, including disks: " + money(b.actual) + " (as of " + when(b.actualAt) + "; Azure runs up to a day behind). The app's own estimate: " + money(b.estimate) + "."
      : "Azure's own bill is checked every 6 hours.";
}

function table(el, head, rows, empty) {
  $(el).innerHTML = rows.length
    ? "<thead><tr>" + head.map(([h, cls]) => '<th class="' + (cls || "") + '">' + h + "</th>").join("") + "</tr></thead><tbody>" +
      rows.map((r) => "<tr>" + r.map((c, i) => '<td class="' + (head[i][1] || "") + '">' + c + "</td>").join("") + "</tr>").join("") + "</tbody>"
    : '<caption class="empty" style="text-align:left">' + empty + "</caption>";
}

function renderTables() {
  table("people", [["Person"], ["Running time", "num"], ["Cost", "num"]],
    v.people.map((p) => [esc(short(p.who)), hrs(p.hours), money(p.usd)]), "Nobody has run the VM yet.");
  table("linux", [["Linux account"], ["GPU hours", "num"], ["Logged in", "num"]],
    v.linux.map((u) => [esc(u.user), u.gpuHours.toFixed(1), hrs(u.loginHours)]), "The VM has not reported any users yet.");
  table("sessions", [["Started"], ["By"], ["Ended"], ["Why it stopped"], ["Length", "num"], ["Cost", "num"]],
    v.sessions.map((s) => [when(s.start), esc(short(s.startedBy)), s.end ? when(s.end) : "Still on", esc(s.reason || ""), hrs(s.hours), money(s.usd)]),
    "No sessions yet.");
  $("log").innerHTML = v.history.length
    ? v.history.map((e) => '<li><time>' + when(e.at) + "</time><span>" + esc(short(e.who)) + ": " + esc(e.what) + "</span></li>").join("")
    : '<li class="empty">Nothing has happened yet.</li>';
}

function renderConnect() {
  const s = v.settings;
  const user = short(v.me);
  $("connect-note").innerHTML = "Open a terminal in the browser at " +
    '<a href="' + esc(s.terminalUrl) + '">' + esc(s.terminalUrl.replace(/^https:\\/\\//, "")) + "</a>, or install cloudflared and add this to ~/.ssh/config to use ssh, VS Code or Jupyter port forwarding. Keep long jobs in tmux, and save anything you need to /data.";
  $("ssh").textContent = "Host gpu-infra\\n  HostName " + s.sshHost + "\\n  User " + user + "\\n  ProxyCommand cloudflared access ssh --hostname %h";
}

function render() {
  if (!v) return;
  $("label").textContent = v.label;
  $("me").textContent = "Signed in as " + v.me;
  renderBand(); renderNow(); renderBudget(); renderTables(); renderConnect();
}

load();
setInterval(load, 10000);
setInterval(() => { if (v && !busy && (v.phase === "on")) { renderBand(); renderBudget(); } }, 15000);
</script>
</body>
</html>`;
