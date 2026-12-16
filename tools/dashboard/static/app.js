"use strict";
// USV benchmark dashboard. Reads /api/overview every 5 s; everything shown comes from the run folders.

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const SERIES = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)", "var(--s5)"];
const KIND_LABEL = { check: "Checks", bench: "Benchmarks", train: "Training", eval: "Evaluation", diag: "Diagnosis", smoke: "Smoke", other: "Other" };
const STATUS_LABEL = { passed: "Passed", failed: "Failed", crashed: "Crashed", timeout: "Timed out", running: "Running", queued: "Queued", cancelled: "Cancelled" };
let data = null, range = 1, openRun = null;

function fmtNum(v, unit) {
  if (v == null || isNaN(v)) return "-";
  if (unit === "steps/s" || Math.abs(v) >= 1000) return v >= 1e6 ? (v / 1e6).toFixed(1) + "M" : v >= 1e4 ? (v / 1e3).toFixed(1) + "k" : Math.round(v).toLocaleString();
  return (Math.abs(v) < 10 ? v.toFixed(2) : Math.round(v).toLocaleString());
}
function when(iso) {
  if (!iso) return "";
  const d = new Date(iso), now = new Date();
  const t = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  if (d.toDateString() === now.toDateString()) return t;
  const y = new Date(now); y.setDate(now.getDate() - 1);
  if (d.toDateString() === y.toDateString()) return "Yesterday, " + t;
  return d.toLocaleDateString([], { month: "short", day: "numeric" }) + ", " + t;
}
function duration(r) {
  if (!r.started || (!r.ended && r.status !== "running")) return "–";
  const end = r.ended ? new Date(r.ended) : new Date();
  const s = Math.max(0, (end - new Date(r.started)) / 1000);
  return s < 60 ? `${Math.round(s)} s` : s < 3600 ? `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}` : `${(s / 3600).toFixed(1)} h`;
}
function pill(status) { return `<span class="pill ${esc(status)}">${esc(STATUS_LABEL[status] || status)}</span>`; }

function filtered() {
  const task = $("f-task").value, kind = $("f-kind").value, status = $("f-status").value;
  const since = Date.now() - range * 86400e3;
  return data.runs.filter((r) => (!task || r.task === task || r.name.includes(task)) && (!kind || r.kind === kind)
    && (!status || r.status === status) && new Date(r.queued || r.started || 0).getTime() >= since);
}

// ------------------------------------------------------------------ left column
function gauge(frac) {
  const cx = 75, cy = 78, r = 62, w = 26;
  const pt = (a, rr) => [cx + rr * Math.cos(Math.PI * (1 - a)), cy - rr * Math.sin(Math.PI * (1 - a))];
  const arc = (a0, a1, color) => {
    const [x0, y0] = pt(a0, r), [x1, y1] = pt(a1, r), [x2, y2] = pt(a1, r - w), [x3, y3] = pt(a0, r - w);
    const big = a1 - a0 > 0.5 ? 1 : 0;
    return `<path d="M${x0} ${y0} A${r} ${r} 0 ${big} 1 ${x1} ${y1} L${x2} ${y2} A${r - w} ${r - w} 0 ${big} 0 ${x3} ${y3} Z" fill="${color}"/>`;
  };
  const f = Math.max(0, Math.min(1, frac));
  const [nx, ny] = pt(f, r + 4);
  $("gauge").innerHTML = arc(0, 1, "#dbe6f1") + (f > 0 ? arc(0, f, "#3d8fe6") : "") +
    `<line x1="${cx}" y1="${cy}" x2="${nx}" y2="${ny}" stroke="#1e3a5a" stroke-width="5" stroke-linecap="round"/>`;
}
function rows(el, items, total, fmt = (v) => v) {
  el.innerHTML = items.length ? items.map(([label, n, color]) => `<div class="row"><span class="sw"></span><span>${esc(label)}</span>
    <span class="meter"><i style="width:${total ? (100 * n / total).toFixed(1) : 0}%;${color ? "background:" + color : ""}"></i></span>
    <span class="num">${esc(fmt(n))}</span></div>`).join("") : `<div class="empty">Nothing yet</div>`;
}
function renderSide(runs) {
  const running = data.runs.filter((r) => r.status === "running").length;
  $("k-running").textContent = running;
  const done = runs.filter((r) => !["queued", "running", "cancelled"].includes(r.status));
  const passed = done.filter((r) => r.status === "passed").length;
  const rate = done.length ? passed / done.length : 0;
  gauge(rate);
  $("k-pass").innerHTML = done.length ? `${Math.round(100 * rate)}<small>%</small>` : "-";
  $("k-pass-bar").style.height = `${100 * rate}%`;
  let cp = 0, ct = 0;
  runs.forEach((r) => { cp += r.summary?.checks_passed || 0; ct += r.summary?.checks_total || 0; });
  $("k-checks").innerHTML = ct ? `${cp}<small>/${ct}</small>` : "-";
  $("k-checks-bar").style.height = ct ? `${100 * cp / ct}%` : "0";
  const byKind = {};
  runs.forEach((r) => (byKind[r.kind] = (byKind[r.kind] || 0) + 1));
  rows($("r-kind"), Object.entries(byKind).sort((a, b) => b[1] - a[1]).map(([k, n]) => [KIND_LABEL[k] || k, n]), runs.length);
  const order = ["passed", "failed", "crashed", "timeout", "running", "queued", "cancelled"];
  const colors = { passed: "#8fd19e", failed: "#ef9a9a", crashed: "#ef9a9a", timeout: "#f3c27a", running: "#9cc6ef", queued: "#c9d4e0", cancelled: "#dfe6ee" };
  const byStatus = {};
  runs.forEach((r) => (byStatus[r.status] = (byStatus[r.status] || 0) + 1));
  rows($("r-status"), order.filter((s) => byStatus[s]).map((s) => [STATUS_LABEL[s], byStatus[s], colors[s]]), runs.length);
  const q = data.queue;
  const qRuns = q ? q.runs.map((id) => data.runs.find((r) => r.id === id)).filter(Boolean) : [];
  const left = qRuns.filter((r) => ["queued", "running"].includes(r.status));
  $("r-queue").innerHTML = !q ? `<div class="empty">No queue started yet</div>` : left.length
    ? left.slice(0, 6).map((r) => `<div class="row" style="grid-template-columns:1fr auto"><span>${esc(r.name)}</span>${pill(r.status)}</div>`).join("")
      + (left.length > 6 ? `<div class="empty">+ ${left.length - 6} more</div>` : "")
    : `<div class="empty">Queue finished ${esc(when(q.finished))}</div>`;
  const m = data.machine || {};
  const num = (k) => (m[k] === undefined || m[k] === "" ? null : Number(m[k]));
  const mrows = [];
  if (num("gpu_temperature_gpu") != null) mrows.push(["GPU temperature", num("gpu_temperature_gpu"), 95, (v) => `${v} °C`]);
  if (num("gpu_utilization_gpu") != null) mrows.push(["GPU busy", num("gpu_utilization_gpu"), 100, (v) => `${v} %`]);
  if (num("gpu_memory_used") != null) mrows.push(["GPU memory", num("gpu_memory_used") / 1024, 24, (v) => `${v.toFixed(1)} GB`]);
  if (num("gpu_power_draw") != null) mrows.push(["GPU power", num("gpu_power_draw"), 450, (v) => `${Math.round(v)} W`]);
  if (num("wifi_quality") != null) mrows.push(["Wi-Fi quality", num("wifi_quality"), 70, (v) => `${v}/70`]);
  $("r-machine").innerHTML = mrows.length ? mrows.map(([l, v, max, f]) => `<div class="row"><span class="sw"></span><span>${esc(l)}</span>
    <span class="meter"><i style="width:${Math.min(100, 100 * v / max)}%"></i></span><span class="num">${esc(f(v))}</span></div>`).join("")
    : `<div class="empty">No health log (start tools/lab/health.py)</div>`;
}

// ------------------------------------------------------------------ chart
function renderChart(runs) {
  const bench = runs.filter((r) => r.kind === "bench" && r.summary?.headline && r.started).sort((a, b) => a.started.localeCompare(b.started));
  const svg = $("chart"), W = 900, H = 210, padL = 8, padB = 22, padT = 8;
  const groups = {};
  bench.forEach((r) => { const key = r.name.replace(/[_ ]r\d+$/, ""); (groups[key] = groups[key] || []).push(r); });
  const times = bench.map((r) => new Date(r.started).getTime());
  const windowStart = Date.now() - range * 86400e3;
  let t0 = times.length ? Math.max(windowStart, Math.min(...times)) : windowStart, t1 = Date.now();
  const pad = Math.max(10 * 60e3, (t1 - t0) * 0.04);
  t0 -= pad;
  const keys = Object.keys(groups).sort((a, b) => Math.max(...groups[b].map((r) => r.summary.headline.value)) -
    Math.max(...groups[a].map((r) => r.summary.headline.value))).slice(0, 5);
  const maxV = Math.max(1, ...keys.flatMap((k) => groups[k].map((r) => r.summary.headline.value)));
  const x = (t) => padL + (W - 2 * padL) * (t - t0) / (t1 - t0);
  const y = (v) => H - padB - (H - padB - padT) * v / (maxV * 1.08);
  let out = `<g class="axis">`;
  for (let i = 0; i <= 4; i++) {
    const t = t0 + (t1 - t0) * i / 4, d = new Date(t);
    const label = t1 - t0 < 2 * 86400e3 ? d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }) : d.toLocaleDateString([], { month: "short", day: "numeric" });
    out += `<text x="${Math.min(W - 30, Math.max(14, x(t)))}" y="${H - 6}" text-anchor="middle">${esc(label)}</text>`;
  }
  out += `<line x1="${padL}" y1="${H - padB}" x2="${W - padL}" y2="${H - padB}" stroke="#dfe6ee"/>`;
  if (keys.length) for (const f of [0.5, 1]) {
    const v = maxV * f, yy = y(v);
    out += `<line x1="${padL}" y1="${yy}" x2="${W - padL}" y2="${yy}" stroke="#eef2f6" stroke-dasharray="3 4"/>` +
      `<text x="${W - padL}" y="${yy - 4}" text-anchor="end">${esc(fmtNum(v, "steps/s"))}</text>`;
  }
  out += `</g>`;
  out += `<rect x="${x(t1) - 1}" y="${padT}" width="2" height="${H - padB - padT}" fill="#eef2f6"/>`;
  keys.forEach((k, i) => {
    const pts = groups[k].map((r) => [x(new Date(r.started).getTime()), y(r.summary.headline.value)]).filter(([px]) => px >= padL);
    if (!pts.length) return;
    let line = "";
    pts.forEach(([px, py], j) => (line += j ? ` H${px.toFixed(1)} V${py.toFixed(1)}` : `M${px.toFixed(1)} ${py.toFixed(1)}`));
    line += ` H${x(t1).toFixed(1)}`;
    const area = `${line} V${H - padB} H${pts[0][0].toFixed(1)} Z`;
    out += `<path d="${area}" fill="${SERIES[i]}" opacity=".22"/><path d="${line}" fill="none" stroke="${SERIES[i]}" stroke-width="2"/>`;
    pts.forEach(([px, py]) => (out += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="3.2" fill="${SERIES[i]}"/>`));
  });
  if (!keys.length) out += `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#8798ab" font-size="13">No benchmark runs in this range</text>`;
  svg.innerHTML = out;
  $("legend").innerHTML = keys.map((k, i) => `<span style="--c:${SERIES[i]}">${esc(k)}</span>`).join("");
  $("t-runs").textContent = runs.length.toLocaleString();
  $("t-best").textContent = bench.length ? fmtNum(Math.max(...bench.map((r) => r.summary.headline.value)), "steps/s") : "-";
  $("t-last").textContent = runs[0] ? when(runs[0].started || runs[0].queued) : "-";
}

// ------------------------------------------------------------------ table
function trendOf(r) {
  const h = r.summary?.headline;
  if (!h) return "";
  const prev = data.runs.find((p) => p.name === r.name && p.id !== r.id && p.summary?.headline && (p.started || "") < (r.started || ""));
  if (!prev) return "";
  const d = (h.value - prev.summary.headline.value) / Math.max(1e-9, Math.abs(prev.summary.headline.value));
  if (Math.abs(d) < 0.02) return "";
  const up = d > 0, n = Math.abs(d) > 0.1 ? 2 : 1, c = up ? "#3fae5a" : "#de5050";
  let p = "";
  for (let i = 0; i < n; i++) { const o = i * 7; p += up ? `<path d="M5 ${15 - o}l7-7 7 7" />` : `<path d="M5 ${7 + o}l7 7 7-7" />`; }
  return `<svg width="24" height="26" viewBox="0 0 24 26" fill="none" stroke="${c}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><title>${up ? "up" : "down"} ${(100 * Math.abs(d)).toFixed(0)}% vs the previous run</title>${p}</svg>`;
}
function renderTable(runs) {
  if (!runs.length) { $("rows").innerHTML = `<div class="empty-state">No runs match. Start a queue (tools/runs/runq.py) or use Launch.</div>`; return; }
  $("rows").innerHTML = runs.slice(0, 200).map((r) => {
    const h = r.summary?.headline, s = r.summary || {};
    const head = h ? `${esc(fmtNum(h.value, h.unit))}<small>${esc(h.unit === "steps/s" ? "" : h.unit)}</small>` : (s.checks_total ? `${s.checks_passed}<small>/${s.checks_total}</small>` : "");
    return `<div class="trow" data-id="${esc(r.id)}"><div class="trend">${trendOf(r)}</div><div class="head">${head}</div>
      <div><div class="name">${esc(r.name)}</div><div class="sub">${esc(when(r.started || r.queued))}${r.task ? " · " + esc(r.task) : ""}</div>
        <div class="tags"><span class="tag kind-${esc(r.kind)}">${esc(KIND_LABEL[r.kind] || r.kind)}</span></div></div>
      <div class="r">${esc(duration(r))}</div><div class="r">${s.checks_total ? `${s.checks_passed}/${s.checks_total}` : "–"}</div>
      <div style="color:var(--muted);font-family:var(--mono);font-size:12px">${esc(r.git_commit || "")}</div><div>${pill(r.status)}</div></div>`;
  }).join("");
}

function render() {
  if (!data) return;
  const runs = filtered();
  renderSide(runs); renderChart(runs); renderTable(runs);
  const tasks = [...new Set(data.runs.map((r) => r.task).filter(Boolean))].sort();
  const sel = $("f-task"), cur = sel.value;
  sel.innerHTML = `<option value="">All tasks</option>` + tasks.map((t) => `<option ${t === cur ? "selected" : ""}>${esc(t)}</option>`).join("");
  const m = data.machine || {};
  const seen = m.time ? (Date.now() - new Date(m.time)) / 60000 : null;
  $("m-dot").className = "dot " + (seen == null ? "" : seen < 3 ? "on" : seen < 15 ? "stale" : "off");
  $("m-seen").textContent = seen == null ? "no health log" : seen < 3 ? "live" : `last seen ${Math.round(seen)} min ago`;
}

async function refresh() {
  try {
    const r = await fetch("/api/overview", { cache: "no-store" });
    data = await r.json();
    render();
    if (openRun) loadRun(openRun, true);
  } catch (e) { $("m-seen").textContent = "dashboard server not reachable"; $("m-dot").className = "dot off"; }
}

// ------------------------------------------------------------------ hover card + drawer
document.addEventListener("mousemove", (e) => {
  const row = e.target.closest?.(".trow"), card = $("hover");
  if (!row || !data) { card.hidden = true; return; }
  const r = data.runs.find((x) => x.id === row.dataset.id);
  if (!r) return;
  const s = r.summary || {};
  card.innerHTML = `<div><div class="k">Kind</div><div class="v">${esc(KIND_LABEL[r.kind] || r.kind)}</div></div>
    <div><div class="k">Checks passed</div><div class="v">${s.checks_total ? `${s.checks_passed} of ${s.checks_total}` : "none"}</div></div>
    <div><div class="k">Started</div><div class="v">${esc(when(r.started) || "not yet")}</div></div>
    <div><div class="k">Exit code</div><div class="v">${r.returncode ?? "-"}</div></div>`;
  card.hidden = false;
  const x = Math.min(window.innerWidth - card.offsetWidth - 16, e.clientX + 18), y = Math.min(window.innerHeight - card.offsetHeight - 16, e.clientY + 14);
  card.style.left = x + "px"; card.style.top = y + "px";
});
document.addEventListener("click", (e) => { const row = e.target.closest?.(".trow"); if (row) loadRun(row.dataset.id); });
$("d-close").onclick = () => { $("drawer").classList.remove("open"); $("drawer").setAttribute("aria-hidden", "true"); openRun = null; };
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("d-close").click(); });

function spark(points) {
  if (!points.length) return "";
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const X = (v) => (x1 > x0 ? 2 + 196 * (v - x0) / (x1 - x0) : 100), Y = (v) => (y1 > y0 ? 26 - 22 * (v - y0) / (y1 - y0) : 14);
  if (points.length === 1) return `<svg viewBox="0 0 200 28"><circle cx="100" cy="14" r="3" fill="#2f7fd8"/></svg>`;
  return `<svg viewBox="0 0 200 28" preserveAspectRatio="none"><path d="${points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`).join(" ")}" fill="none" stroke="#2f7fd8" stroke-width="1.6"/></svg>`;
}
async function loadRun(id, quiet) {
  openRun = id;
  const res = await fetch(`/api/run/${encodeURIComponent(id)}`, { cache: "no-store" });
  if (!res.ok) return;
  const d = await res.json(), m = d.meta;
  $("d-title").textContent = m.name;
  $("d-sub").innerHTML = `${pill(m.status)} &nbsp; ${esc(KIND_LABEL[m.kind] || m.kind)}${m.task ? " · " + esc(m.task) : ""}`;
  const metrics = Object.entries(d.metrics);
  $("d-body").innerHTML = `
    <h4>Run</h4><div class="kv"><span>Started</span><b>${esc(m.started || "not yet")}</b><span>Ended</span><b>${esc(m.ended || "-")}</b>
      <span>Machine</span><b>${esc(m.machine)}</b><span>Commit</span><b>${esc(m.git_commit || "-")}</b><span>Exit code</span><b>${m.returncode ?? "-"}</b>
      <span>Command</span><b style="font-family:var(--mono);font-size:12px">${esc((m.command || []).slice(2).join(" "))}</b></div>
    <h4>Checks (${d.checks.filter((c) => c.pass).length} of ${d.checks.length} passed)</h4>
    ${d.checks.map((c) => `<div class="check">${pill(c.pass ? "passed" : "failed")}<div><div>${esc(c.name)}</div><div class="d">${esc(c.detail)}</div></div></div>`).join("") || `<div class="empty">No checks in this run</div>`}
    <h4>Metrics</h4>${metrics.map(([k, pts]) => `<div class="spark"><span>${esc(k)}</span>${spark(pts)}<span class="v">${esc(fmtNum(pts[pts.length - 1][1]))}</span></div>`).join("") || `<div class="empty">No metrics</div>`}
    <h4>Media</h4>${d.media.length ? `<div class="media">${d.media.map((f) => `<a href="/media/${encodeURIComponent(m.id)}/${encodeURIComponent(f)}" target="_blank" rel="noopener">${/\.(png|jpe?g|gif)$/i.test(f) ? `<img src="/media/${encodeURIComponent(m.id)}/${encodeURIComponent(f)}" alt="${esc(f)}" loading="lazy">` : ""}<span>${esc(f)}</span></a>`).join("")}</div>` : `<div class="empty">No pictures or clips</div>`}
    <h4>Log (last lines)</h4><pre class="log">${esc(d.log.join("\n"))}</pre>`;
  if (!quiet) { $("drawer").classList.add("open"); $("drawer").setAttribute("aria-hidden", "false"); }
}

// ------------------------------------------------------------------ navigation
document.querySelectorAll(".rail button").forEach((b) => (b.onclick = () => show(b.dataset.view)));
function show(view) {
  document.querySelectorAll(".rail button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  ["overview", "launch", "machine"].forEach((v) => ($(`view-${v}`).hidden = v !== view));
  if (view === "launch") Wizard.open();
  if (view === "machine") renderMachine();
}
$("tabs").onclick = (e) => {
  const b = e.target.closest("button"); if (!b) return;
  range = Number(b.dataset.range);
  document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("active", x === b));
  render();
};
["f-task", "f-kind", "f-status"].forEach((id) => ($(id).onchange = render));

function renderMachine() {
  const m = (data && data.machine) || {}, s = (data && data.gpu_temp) || [];
  const fields = [["Time of last sample", m.time], ["Uptime", m.uptime_s ? `${(m.uptime_s / 86400).toFixed(1)} days` : ""],
    ["Load (1 min)", m.load1], ["Memory free", m.mem_avail_mb ? `${(m.mem_avail_mb / 1024).toFixed(1)} GB` : ""],
    ["Disk free", m.disk_free_gb ? `${m.disk_free_gb} GB` : ""], ["CPU temperature", m.cpu_temp_c ? `${m.cpu_temp_c} °C` : ""],
    ["GPU temperature", m.gpu_temperature_gpu ? `${m.gpu_temperature_gpu} °C` : ""], ["GPU power", m.gpu_power_draw ? `${m.gpu_power_draw} W` : ""],
    ["GPU processes", m.gpu_procs], ["Wi-Fi", m.wifi_quality ? `${m.wifi_quality}/70 (${m.wifi_level_dbm} dBm)` : ""],
    ["Address", m.ip], ["Tailscale online", m.tailscale_online], ["Probe errors", m.errors || "none"]];
  $("machine").innerHTML = `<div class="panel"><h2>Lab machine</h2><p class="lead">From the health log (tools/lab/health.py, one line a minute).
    A gap in this log means the machine stopped; lines continuing while Tailscale is offline mean only the network dropped.</p>
    <div class="kv" style="grid-template-columns:200px 1fr;font-size:14px">${fields.map(([k, v]) => `<span>${esc(k)}</span><b>${esc(v ?? "-")}</b>`).join("")}</div>
    <h4 style="font-size:12px;letter-spacing:.05em;text-transform:uppercase;color:var(--rail);margin:22px 0 8px">GPU temperature, last hours</h4>
    <div style="height:60px">${spark(s.map((p, i) => [i, p[1]]))}</div></div>`;
}

// ------------------------------------------------------------------ launch wizard
const TRAINABLE = ["Usv-HoldCourse-v0", "Usv-StationKeep-v0", "Usv-Waypoints-v0", "Usv-PathFollow-v0"];
const JOBS = {
  smoke: { label: "Smoke test", about: "Boats float, nothing goes NaN (30 s)", kind: "smoke", script: "usv_lab/scripts/smoke.py",
    args: (c) => ["--task", c.task, "--sea", c.sea, "--steps", 300, "--num_envs", c.envs] },
  sensors: { label: "Sensor checks", about: "IMU, camera mount, render isolation", kind: "check", script: "usv_lab/scripts/check_sensors.py",
    args: (c) => ["--task", c.task, "--num_envs", 4] },
  tanker: { label: "Tanker checks", about: "Second vessel: draft, treadmill, camera, lidar, touch", kind: "check", script: "usv_lab/scripts/check_tanker.py",
    only: (t) => t.includes("Tanker"), args: (c) => ["--task", c.task, "--sea", c.sea] },
  bench: { label: "Benchmark", about: "Throughput with a sensor set", kind: "bench", script: "usv_lab/scripts/bench.py",
    args: (c) => ["--task", c.task, "--num_envs", c.envs, "--sensors", c.sensors, "--sea", c.sea] },
  train: { label: "Train (skrl PPO)", about: "Isaac Lab's trainer; TensorBoard logs", kind: "train", script: "isaaclab:train",
    only: (t) => TRAINABLE.includes(t),
    args: (c) => ["--rl_library", "skrl", "--task", c.task, "--num_envs", c.envs, "--max_iterations", c.iters, ...(c.video ? ["--video", "--video_length", 300] : [])] },
  eval: { label: "Evaluate policy", about: "Fixed seeds, success rate, vs zero and random", kind: "eval", script: "usv_lab/scripts/eval_task.py",
    only: (t) => TRAINABLE.includes(t), args: (c) => ["--task", c.task, "--policy", c.policy] },
};
const Wizard = {
  step: 0, info: null, cfg: { task: "", job: "smoke", envs: 1024, sea: "waves", sensors: "none", iters: 300, video: false, policy: "trained" },
  async open() {
    if (!this.info) {
      $("wizard").innerHTML = `<div class="panel"><p class="lead">Checking this machine…</p></div>`;
      try { this.info = await (await fetch("/api/wizard", { cache: "no-store" })).json(); }
      catch (e) { $("wizard").innerHTML = `<div class="panel"><div class="note err">Could not reach the dashboard server.</div></div>`; return; }
      this.cfg.task = this.info.tasks[0] || "";
    }
    this.draw();
  },
  ready() { return this.info && !this.info.doctor.some((d) => d.status === "fail"); },
  jobs() { return Object.entries(JOBS).filter(([, j]) => !j.only || j.only(this.cfg.task)); },
  queue() {
    const j = JOBS[this.cfg.job];
    return [{ name: `${j.label}: ${this.cfg.task}`, kind: j.kind, task: this.cfg.task, script: j.script, args: j.args(this.cfg).map(String),
      timeout_s: j.kind === "train" ? 7200 : 1800 }];
  },
  draw() {
    const steps = ["Check setup", "Choose task", "Configure", "Review and launch"];
    const head = `<div class="steps">${steps.map((s, i) => `<button class="${i === this.step ? "active" : ""} ${i < this.step ? "done" : ""}" data-step="${i}"><b>Step ${i + 1}</b>${esc(s)}</button>`).join("")}</div>`;
    let body = "";
    const info = this.info;
    if (this.step === 0) {
      const icon = { ok: "passed", warn: "timeout", fail: "failed" }, word = { ok: "OK", warn: "Warn", fail: "Fix" };
      body = `<div class="panel"><h2>Is this machine ready?</h2><p class="lead">Isaac Lab, the driver, our packages inside Isaac Lab's own Python, and the things that broke the first install.</p>
        ${info.doctor.map((d) => `<div class="doc"><span class="pill ${icon[d.status]}">${word[d.status]}</span><b style="font-weight:500">${esc(d.name)}</b><span>${esc(d.detail)}</span>${d.fix ? `<span class="fix">${esc(d.fix)}</span>` : ""}</div>`).join("")}
        <div class="note ${this.ready() ? "ok" : "err"}">${this.ready() ? "Ready to run." : "Fix the items marked Fix, then check again."}</div>
        <div class="actions"><button class="btn" data-act="recheck">Check again</button><button class="btn primary" data-act="next" ${this.ready() ? "" : "disabled"}>Next</button></div></div>`;
    } else if (this.step === 1) {
      const about = { "Usv-Float-v0": "One boat per world floating in waves; no task. Physics and sensor checks.",
        "Usv-HoldCourse-v0": "Practice task: hold a target speed and heading in waves. Trains in minutes.",
        "Usv-Float-Tanker-v0": "Ego boat plus a 60 m tanker per world on a steady course. Base for refuelling.",
        "Usv-StationKeep-v0": "Reach a point 2-10 m away and hold it and a heading in waves.",
        "Usv-Waypoints-v0": "Reach a chain of 4 waypoints in order. Metric: waypoints per episode.",
        "Usv-PathFollow-v0": "The waypoint chain, staying on the straight line between them." };
      body = `<div class="panel"><h2>Which task?</h2><p class="lead">Every registered task (usv_lab/tasks/__init__.py).</p><div class="grid-cards">
        ${info.tasks.map((t) => `<button class="choice ${t === this.cfg.task ? "sel" : ""}" data-task="${esc(t)}"><b>${esc(t)}</b><span>${esc(about[t] || "Registered task")}</span></button>`).join("")}</div>
        <div class="actions"><button class="btn" data-act="back">Back</button><button class="btn primary" data-act="next">Next</button></div></div>`;
    } else if (this.step === 2) {
      if (!this.jobs().some(([k]) => k === this.cfg.job)) this.cfg.job = this.jobs()[0][0];
      const j = JOBS[this.cfg.job], c = this.cfg;
      const needs = (f) => j.args({ ...c, task: c.task }).includes(f);
      body = `<div class="panel"><h2>What to run on ${esc(c.task)}?</h2><p class="lead">Each choice maps to a script and its real options.</p>
        <div class="grid-cards" style="margin-bottom:22px">${this.jobs().map(([k, x]) => `<button class="choice ${k === c.job ? "sel" : ""}" data-job="${k}"><b>${esc(x.label)}</b><span>${esc(x.about)}</span></button>`).join("")}</div>
        <div class="form">
          ${needs("--num_envs") ? `<label for="w-envs">Parallel worlds</label><select id="w-envs">${[16, 64, 256, 1024, 2048, 4096].map((n) => `<option ${n === Number(c.envs) ? "selected" : ""}>${n}</option>`).join("")}</select>
            <div class="hint">Cameras top out near 2,048 worlds on the 24 GB card; physics alone runs 4,096.</div>` : ""}
          ${needs("--sea") ? `<label for="w-sea">Sea</label><select id="w-sea"><option value="waves" ${c.sea === "waves" ? "selected" : ""}>Waves (task default)</option><option value="flat" ${c.sea === "flat" ? "selected" : ""}>Flat water</option></select>` : ""}
          ${needs("--sensors") ? `<label for="w-sensors">Sensors</label><select id="w-sensors">${["none", "imu", "camera", "lidar", "all"].map((s) => `<option ${s === c.sensors ? "selected" : ""}>${s}</option>`).join("")}</select>` : ""}
          ${needs("--policy") ? `<label for="w-policy">Policy</label><select id="w-policy">${[["trained", "Last trained checkpoint"], ["zero", "Zero commands (baseline)"], ["random", "Random commands (baseline)"]].map(([v, l]) => `<option value="${v}" ${v === c.policy ? "selected" : ""}>${l}</option>`).join("")}</select>` : ""}
          ${needs("--max_iterations") ? `<label for="w-iters">PPO iterations</label><input id="w-iters" type="number" min="1" max="20000" value="${c.iters}"><div class="hint">300 iterations at 1,024 worlds take about 5 minutes.</div>
            <label for="w-video">Record video</label><input id="w-video" type="checkbox" ${c.video ? "checked" : ""}>` : ""}
        </div><div id="w-err"></div>
        <div class="actions"><button class="btn" data-act="back">Back</button><button class="btn primary" data-act="next">Review</button></div></div>`;
    } else {
      const q = this.queue();
      const cmd = `python3 tools/runs/runq.py run my_queue.json      # my_queue.json:\n${JSON.stringify(q, null, 1)}`;
      body = `<div class="panel"><h2>Review and launch</h2><p class="lead">This job goes into the queue; the run appears on Overview within seconds and fills in live.</p>
        <pre class="code">${esc(cmd)}</pre>
        ${info.allow_launch ? "" : `<div class="note info">Launching from this page is off (the server was started without --allow-launch). Copy the queue above into a file and run the command on the lab machine.</div>`}
        <div id="w-result"></div>
        <div class="actions"><button class="btn" data-act="back">Back</button><button class="btn" data-act="copy">Copy</button>
          <button class="btn primary" data-act="launch" ${info.allow_launch ? "" : "disabled"}>Add to queue</button></div></div>`;
    }
    $("wizard").innerHTML = head + body;
  },
  readForm() {
    const v = (id) => ($(id) ? $(id).value : null);
    if (v("w-envs")) this.cfg.envs = Number(v("w-envs"));
    if (v("w-sea")) this.cfg.sea = v("w-sea");
    if (v("w-sensors")) this.cfg.sensors = v("w-sensors");
    if (v("w-policy")) this.cfg.policy = v("w-policy");
    if ($("w-video")) this.cfg.video = $("w-video").checked;
    if (v("w-iters") !== null) {
      const n = Number(v("w-iters"));
      if (!Number.isInteger(n) || n < 1 || n > 20000) { $("w-err").innerHTML = `<div class="note err">PPO iterations must be a whole number from 1 to 20,000.</div>`; return false; }
      this.cfg.iters = n;
    }
    return true;
  },
};
$("wizard").addEventListener("input", () => { if ($("w-err")) $("w-err").innerHTML = ""; });
$("wizard").addEventListener("click", async (e) => {
  const b = e.target.closest("button"); if (!b) return;
  const W = Wizard;
  if (b.dataset.step !== undefined) { const s = Number(b.dataset.step); if (s <= W.step || (s > 0 && W.ready())) { if (W.step === 2 && !W.readForm()) return; W.step = s; W.draw(); } return; }
  if (b.dataset.task) { W.cfg.task = b.dataset.task; W.draw(); return; }
  if (b.dataset.job) { W.readForm(); W.cfg.job = b.dataset.job; W.draw(); return; }
  const act = b.dataset.act;
  if (act === "recheck") { W.info = null; W.open(); }
  if (act === "back") { W.step = Math.max(0, W.step - 1); W.draw(); }
  if (act === "next") { if (W.step === 2 && !W.readForm()) return; W.step = Math.min(3, W.step + 1); W.draw(); }
  if (act === "copy") { navigator.clipboard?.writeText(JSON.stringify(W.queue(), null, 1)); b.textContent = "Copied"; }
  if (act === "launch") {
    b.disabled = true;
    const res = await fetch("/api/launch", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(W.queue()) });
    const out = await res.json();
    $("w-result").innerHTML = res.ok ? `<div class="note ok">Queued. It shows up on Overview now.</div>` : `<div class="note err">${esc(out.error || "Could not queue")}</div>`;
    if (res.ok) setTimeout(() => show("overview"), 900); else b.disabled = false;
  }
});

refresh();
setInterval(refresh, 5000);
