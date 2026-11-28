// Elastic Collisions — interactive front end.
//
// Physics: the C++ engine (compiled to WebAssembly, see build_web.sh) solves a
// whole shot exactly, event by event, and returns the state at every collision.
// Between two events each disk moves in a straight line with constant friction
// deceleration a = mu*g, so the renderer evaluates the exact closed-form
// position at every frame — no time-stepping, no accumulated error.
"use strict";

// ---------------------------------------------------------------------------
// Level (fixed for now): the "free kick" layout of examples/game_4.ini
// ---------------------------------------------------------------------------
const LEVEL = {
  table: { width: 10, height: 5, maxVelocity: 10 },   // m, m, m/s at full power
  physics: { mu: 0.1, g: 9.80665 },
  disks: [
    { x:  0.0, y:  0.01, r: 0.15, m: 0.5, team: "ball" },
    { x: -2.0, y:  0.0,  r: 0.2,  m: 1.0, team: "left" },
    { x: -2.0, y:  1.5,  r: 0.2,  m: 1.0, team: "left" },
    { x: -2.0, y: -1.5,  r: 0.2,  m: 1.0, team: "left" },
    { x:  2.0, y:  0.22, r: 0.2,  m: 1.0, team: "right" },
    { x:  2.0, y: -0.22, r: 0.2,  m: 1.0, team: "right" },
    { x:  4.0, y:  0.0,  r: 0.2,  m: 1.0, team: "right" },
  ],
};

const TEAM_COLORS = {
  ball:  { fill: "#f4f1ea", edge: "#9c978c", trail: "#ffffff" },
  left:  { fill: "#e8604c", edge: "#8f2f22", trail: "#ff8a75" },
  right: { fill: "#4c8de8", edge: "#1f4e8f", trail: "#7fb3ff" },
};

const ARROW_MAX = 2.0;       // arrow length (m, from the disk edge) at 100 % power
const RAIL = 0.32;           // cushion width drawn around the table (m)
const DRAG_THRESHOLD = 6;    // px of movement that turns a press into a drag-shot

// ---------------------------------------------------------------------------
// DOM
// ---------------------------------------------------------------------------
const canvas = document.getElementById("table");
const ctx = canvas.getContext("2d");
const el = (id) => document.getElementById(id);
const ui = {
  status: el("status"), shots: el("stat-shots"), time: el("stat-time"),
  events: el("stat-events"), energy: el("stat-energy"), info: el("engine-info"),
  skip: el("btn-skip"), trails: el("btn-trails"), reset: el("btn-reset"),
};

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
let engine = null;            // wasm module
let table = null;             // engine Table instance
const N = LEVEL.disks.length;
const A_FRIC = LEVEL.physics.mu * LEVEL.physics.g;

let mode = "loading";         // loading | idle | aiming | rolling
let speed = 1;
let showTrails = true;
let shots = 0;

// Current positions/velocities as flat arrays [x0, y0, x1, y1, ...]
const pos = new Float64Array(2 * N);
const vel = new Float64Array(2 * N);

// Shot playback
let shot = null;              // { rec: Float64Array, n, t0, tEnd, seg, simT }
let trails = [];              // per disk: array of [x, y] event points
let flashes = [];             // { x, y, r, born }
let frameNow = 0;             // timestamp of the frame being computed (rAF clock)

// Aiming
let aim = null;               // { disk, started, downX, downY, dragged, leftDisk, power, angle, dir }
let hover = -1;
let mouse = { x: 0, y: 0, inside: false };   // world coordinates

// View transform (world metres -> CSS pixels)
let view = { scale: 1, ox: 0, oy: 0, cssW: 0, cssH: 0 };

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------
function newTable() {
  if (table) table.delete();
  const { width, height, maxVelocity } = LEVEL.table;
  table = new engine.Table(width, height, maxVelocity, LEVEL.physics.mu, LEVEL.physics.g);
  LEVEL.disks.forEach((d, i) => {
    table.addDisk(d.x, d.y, d.r, d.m);
    pos[2 * i] = d.x; pos[2 * i + 1] = d.y;
  });
  vel.fill(0);
  shot = null; trails = []; flashes = []; shots = 0;
  setMode("idle");
}

function fire(diskIndex, power, angleDeg) {
  const t0 = performance.now();
  const rec = table.shoot(diskIndex, power, angleDeg);
  const ms = performance.now() - t0;
  const stride = 1 + 4 * N;
  const n = rec.length / stride;
  shot = { rec, stride, n, t0: rec[0], tEnd: rec[(n - 1) * stride] - rec[0], seg: 0, simT: 0 };
  trails = Array.from({ length: N }, (_, i) => [[rec[1 + 4 * i], rec[2 + 4 * i]]]);
  flashes = [];
  shots++;
  ui.info.textContent =
    `Last shot solved exactly by the C++ engine: ${n - 1} events, ` +
    `${shot.tEnd.toFixed(3)} s of motion, in ${ms.toFixed(2)} ms.`;
  setMode("rolling");
}

// Exact state at shot time `t` (seconds since the kick), written into pos/vel.
function evaluate(t) {
  const { rec, stride, n } = shot;
  // advance the segment pointer, spawning flashes / trail points for crossed events
  while (shot.seg + 1 < n && rec[(shot.seg + 1) * stride] - shot.t0 <= t) {
    shot.seg++;
    onEvent(shot.seg);
  }
  const base = shot.seg * stride;
  const tau = t - (rec[base] - shot.t0);
  for (let i = 0; i < N; i++) {
    const o = base + 1 + 4 * i;
    let x = rec[o], y = rec[o + 1], vx = rec[o + 2], vy = rec[o + 3];
    const v = Math.hypot(vx, vy);
    if (v > 0) {
      const ts = Math.min(tau, v / A_FRIC);           // the disk stops at v / a
      const d = v * ts - 0.5 * A_FRIC * ts * ts;
      const ux = vx / v, uy = vy / v, vNew = v - A_FRIC * ts;
      x += d * ux; y += d * uy; vx = vNew * ux; vy = vNew * uy;
    }
    pos[2 * i] = x; pos[2 * i + 1] = y; vel[2 * i] = vx; vel[2 * i + 1] = vy;
  }
}

// Called once when playback crosses event k: extend trails and flash the disks
// whose velocity jumped (i.e. took part in the collision).
function onEvent(k) {
  const { rec, stride } = shot;
  for (let i = 0; i < N; i++) {
    const o = k * stride + 1 + 4 * i;
    const x = rec[o], y = rec[o + 1];
    const last = trails[i][trails[i].length - 1];
    if (Math.hypot(x - last[0], y - last[1]) > 1e-9) trails[i].push([x, y]);
    // exact velocity just before the event, propagated from the previous record
    const p = (k - 1) * stride + 1 + 4 * i;
    const pv = Math.hypot(rec[p + 2], rec[p + 3]);
    const dt = rec[k * stride] - rec[(k - 1) * stride];
    const vBefore = Math.max(0, pv - A_FRIC * dt);
    let bx = 0, by = 0;
    if (pv > 0) { bx = rec[p + 2] / pv * vBefore; by = rec[p + 3] / pv * vBefore; }
    if (Math.hypot(rec[o + 2] - bx, rec[o + 3] - by) > 1e-6) {
      flashes.push({ x, y, r: LEVEL.disks[i].r, born: frameNow });
    }
  }
}

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------
function toWorld(evt) {
  const rect = canvas.getBoundingClientRect();
  const px = evt.clientX - rect.left, py = evt.clientY - rect.top;
  return { x: (px - view.ox) / view.scale, y: -(py - view.oy) / view.scale, px, py };
}

function diskAt(x, y) {
  let best = -1, bestD = Infinity;
  for (let i = 0; i < N; i++) {
    const d = Math.hypot(x - pos[2 * i], y - pos[2 * i + 1]);
    const grab = LEVEL.disks[i].r + 0.08;               // a little forgiving
    if (d < grab && d < bestD) { best = i; bestD = d; }
  }
  return best;
}

function updateAim() {
  const i = aim.disk, cx = pos[2 * i], cy = pos[2 * i + 1], r = LEVEL.disks[i].r;
  const dx = mouse.x - cx, dy = mouse.y - cy, dist = Math.hypot(dx, dy);
  if (dist > r) aim.leftDisk = true;
  if (!aim.leftDisk || dist < 1e-9) {
    // just selected: the arrow pops out horizontally and waits for the mouse
    aim.dir = [1, 0];
    aim.power = 0;
  } else {
    aim.dir = [dx / dist, dy / dist];
    aim.power = Math.min(1, Math.max(0, (dist - r) / ARROW_MAX));
  }
  aim.angle = Math.atan2(aim.dir[1], aim.dir[0]) * 180 / Math.PI;
}

function startAim(i, w) {
  aim = { disk: i, started: performance.now(), downX: w.px, downY: w.py,
          dragged: false, leftDisk: false, power: 0, angle: 0, dir: [1, 0] };
  updateAim();
  setMode("aiming");
}

function cancelAim() { aim = null; setMode("idle"); }

function releaseShot() {
  if (!aim) return;
  if (aim.power < 0.01) { cancelAim(); return; }
  const { disk, power, angle } = aim;
  aim = null;
  fire(disk, power, angle);
}

canvas.addEventListener("pointermove", (e) => {
  const w = toWorld(e);
  mouse = { x: w.x, y: w.y, inside: true };
  if (mode === "aiming") {
    if (e.buttons && Math.hypot(w.px - aim.downX, w.py - aim.downY) > DRAG_THRESHOLD) aim.dragged = true;
    updateAim();
  } else if (mode === "idle") {
    hover = diskAt(w.x, w.y);
    canvas.style.cursor = hover >= 0 ? "pointer" : "default";
  }
});

canvas.addEventListener("pointerleave", () => { mouse.inside = false; hover = -1; });

canvas.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  const w = toWorld(e);
  mouse = { x: w.x, y: w.y, inside: true };
  if (mode === "idle") {
    const i = diskAt(w.x, w.y);
    if (i >= 0) { canvas.setPointerCapture(e.pointerId); startAim(i, w); }
  } else if (mode === "aiming") {
    updateAim();
    // a click back on the selected disk (before pulling the arrow out) deselects it
    if (!aim.leftDisk) cancelAim(); else releaseShot();
  }
});

canvas.addEventListener("pointerup", (e) => {
  if (mode === "aiming" && aim.dragged) { updateAim(); releaseShot(); }
});

canvas.addEventListener("contextmenu", (e) => {
  if (mode === "aiming") { e.preventDefault(); cancelAim(); }
});

window.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLButtonElement && (e.key === " " || e.key === "Enter")) return;
  if (e.key === "Escape" && mode === "aiming") cancelAim();
  else if (e.key === " " && mode === "rolling") { e.preventDefault(); skip(); }
  else if (e.key === "t" || e.key === "T") toggleTrails();
  else if ((e.key === "r" || e.key === "R") && engine) newTable();
});

document.querySelectorAll(".speed button").forEach((b) => {
  b.addEventListener("click", () => {
    speed = parseFloat(b.dataset.speed);
    document.querySelectorAll(".speed button").forEach((o) => o.classList.toggle("active", o === b));
  });
});
ui.skip.addEventListener("click", skip);
ui.trails.addEventListener("click", toggleTrails);
ui.reset.addEventListener("click", () => engine && newTable());

function skip() {
  if (mode !== "rolling") return;
  shot.simT = shot.tEnd;
  evaluate(shot.tEnd);   // cross all remaining events now (completes the trails)…
  flashes = [];          // …without a burst of collision flashes
}

function toggleTrails() {
  showTrails = !showTrails;
  ui.trails.classList.toggle("active", showTrails);
}

function setMode(m) {
  mode = m;
  ui.skip.disabled = m !== "rolling";
  if (m !== "idle") { hover = -1; canvas.style.cursor = m === "aiming" ? "crosshair" : "default"; }
  else canvas.style.cursor = "default";
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------
function resize() {
  const { width: W, height: H } = LEVEL.table;
  const cssW = canvas.parentElement.clientWidth;
  const cssH = Math.min(cssW * (H + 2 * RAIL) / (W + 2 * RAIL), window.innerHeight * 0.72);
  const scale = Math.min(cssW / (W + 2 * RAIL), cssH / (H + 2 * RAIL));
  const dpr = window.devicePixelRatio || 1;
  canvas.style.height = cssH + "px";
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  view = { scale, ox: cssW / 2, oy: cssH / 2, cssW, cssH, dpr };
}

// world -> canvas pixel helpers (y axis up in world, down on screen)
const sx = (x) => view.ox + x * view.scale;
const sy = (y) => view.oy - y * view.scale;
const sl = (l) => l * view.scale;

function drawTable() {
  const { width: W, height: H } = LEVEL.table;
  ctx.fillStyle = "#14181d";
  ctx.fillRect(0, 0, view.cssW, view.cssH);

  // rail
  roundRect(sx(-W / 2 - RAIL), sy(H / 2 + RAIL), sl(W + 2 * RAIL), sl(H + 2 * RAIL), sl(0.22));
  ctx.fillStyle = "#3b2a1e";
  ctx.fill();

  // felt
  const g = ctx.createRadialGradient(sx(0), sy(0), sl(0.5), sx(0), sy(0), sl(W * 0.62));
  g.addColorStop(0, "#2f8a55");
  g.addColorStop(1, "#1d6a3f");
  ctx.fillStyle = g;
  ctx.fillRect(sx(-W / 2), sy(H / 2), sl(W), sl(H));

  // pitch markings (decorative)
  ctx.strokeStyle = "rgba(255,255,255,0.13)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(sx(0), sy(H / 2)); ctx.lineTo(sx(0), sy(-H / 2));
  ctx.moveTo(sx(0.9), sy(0)); ctx.arc(sx(0), sy(0), sl(0.9), 0, Math.PI * 2);
  ctx.stroke();
}

function drawTrails() {
  if (!showTrails || !shot) return;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (let i = 0; i < N; i++) {
    const pts = trails[i];
    const cx = pos[2 * i], cy = pos[2 * i + 1];
    const last = pts[pts.length - 1];
    if (pts.length < 2 && Math.hypot(cx - last[0], cy - last[1]) < 1e-6) continue;
    ctx.strokeStyle = TEAM_COLORS[LEVEL.disks[i].team].trail;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = Math.max(1.5, sl(0.035));
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(sx(pts[0][0]), sy(pts[0][1]));
    for (let k = 1; k < pts.length; k++) ctx.lineTo(sx(pts[k][0]), sy(pts[k][1]));
    ctx.lineTo(sx(cx), sy(cy));
    ctx.stroke();
    // bounce points
    ctx.globalAlpha = 0.8;
    ctx.fillStyle = ctx.strokeStyle;
    for (let k = 1; k < pts.length; k++) {
      ctx.beginPath(); ctx.arc(sx(pts[k][0]), sy(pts[k][1]), Math.max(2, sl(0.03)), 0, Math.PI * 2); ctx.fill();
    }
    ctx.globalAlpha = 1;
  }
}

function drawFlashes(now) {
  const LIFE = 380;
  flashes = flashes.filter((f) => now - f.born < LIFE);
  for (const f of flashes) {
    const k = Math.max(0, (now - f.born) / LIFE);
    ctx.strokeStyle = `rgba(255,236,170,${0.85 * (1 - k)})`;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(sx(f.x), sy(f.y), sl(f.r * (1.05 + 0.9 * k)), 0, Math.PI * 2);
    ctx.stroke();
  }
}

function drawDisks() {
  for (let i = 0; i < N; i++) {
    const d = LEVEL.disks[i], c = TEAM_COLORS[d.team];
    const x = sx(pos[2 * i]), y = sy(pos[2 * i + 1]), r = sl(d.r);

    // shadow
    ctx.fillStyle = "rgba(0,0,0,0.28)";
    ctx.beginPath(); ctx.arc(x + r * 0.12, y + r * 0.16, r, 0, Math.PI * 2); ctx.fill();

    const g = ctx.createRadialGradient(x - r * 0.35, y - r * 0.4, r * 0.1, x, y, r);
    g.addColorStop(0, "#ffffff");
    g.addColorStop(0.25, c.fill);
    g.addColorStop(1, c.edge);
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();

    const selected = aim && aim.disk === i;
    if (selected || hover === i) {
      ctx.strokeStyle = selected ? "#f2b84b" : "rgba(255,255,255,0.85)";
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(x, y, r + 3, 0, Math.PI * 2); ctx.stroke();
    }
  }
}

function powerColor(p) {
  // green -> amber -> red
  const h = 130 - 130 * p;
  return `hsl(${h}, 85%, 58%)`;
}

function drawAim(now) {
  if (mode !== "aiming" || !aim) return;
  const i = aim.disk, r = LEVEL.disks[i].r;
  const cx = pos[2 * i], cy = pos[2 * i + 1];

  // power range guide
  ctx.setLineDash([4, 6]);
  ctx.strokeStyle = "rgba(255,255,255,0.18)";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.arc(sx(cx), sy(cy), sl(r + ARROW_MAX), 0, Math.PI * 2); ctx.stroke();
  ctx.setLineDash([]);

  // The arrow pops out horizontally when the disk is selected, then follows the
  // mouse. Before the mouse leaves the disk it shows a short pulsing hint.
  const pop = Math.min(1, (now - aim.started) / 160);
  const ease = 1 - Math.pow(1 - pop, 3);
  let len, color;
  if (!aim.leftDisk) {
    len = (0.35 + 0.05 * Math.sin(now / 160)) * ease;
    color = "rgba(255,255,255,0.75)";
  } else {
    len = Math.max(aim.power * ARROW_MAX, 0.02);
    color = powerColor(aim.power);
  }
  const [ux, uy] = aim.dir;
  const x0 = cx + ux * r, y0 = cy + uy * r;
  const x1 = x0 + ux * len, y1 = y0 + uy * len;
  const head = Math.min(sl(0.22), sl(len) * 0.6);
  const width = Math.max(3, sl(0.06));

  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  const hx = sx(x1) - ux * head, hy = sy(y1) + uy * head;   // base of the head (screen)
  ctx.beginPath(); ctx.moveTo(sx(x0), sy(y0)); ctx.lineTo(hx, hy); ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(sx(x1), sy(y1));
  ctx.lineTo(hx - uy * head * 0.6, hy - ux * head * 0.6);
  ctx.lineTo(hx + uy * head * 0.6, hy + ux * head * 0.6);
  ctx.closePath(); ctx.fill();

  if (aim.leftDisk) {
    const label = `${Math.round(aim.power * 100)}%  ·  ${((aim.angle + 360) % 360).toFixed(0)}°`;
    ctx.font = "600 13px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const tx = sx(x1) + ux * 34, ty = sy(y1) - uy * 22;
    ctx.fillStyle = "rgba(10,14,18,0.7)";
    const w = ctx.measureText(label).width + 14;
    roundRect(tx - w / 2, ty - 11, w, 22, 6); ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.fillText(label, tx, ty);
  }
}

function roundRect(x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function kineticEnergy() {
  let e = 0;
  for (let i = 0; i < N; i++) e += 0.5 * LEVEL.disks[i].m * (vel[2 * i] ** 2 + vel[2 * i + 1] ** 2);
  return e;
}

function updateHud() {
  ui.shots.textContent = shots;
  ui.energy.textContent = kineticEnergy().toFixed(3) + " J";
  if (shot) {
    ui.time.textContent = shot.simT.toFixed(2) + " s";
    ui.events.textContent = `${shot.seg} / ${shot.n - 1}`;
  }
  if (mode === "idle") ui.status.textContent = "Click a disk to aim";
  else if (mode === "aiming") {
    ui.status.textContent = aim.leftDisk
      ? `Aiming — power ${Math.round(aim.power * 100)}%, ${((aim.angle + 360) % 360).toFixed(1)}° · click to shoot`
      : "Move the mouse out of the disk to aim · click the disk again to cancel";
  } else if (mode === "rolling") ui.status.textContent = `Rolling at ${speed}× — Space to skip`;
}

// ---------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------
let lastFrame = performance.now();

function frame(now) {
  const dt = Math.min(0.1, (now - lastFrame) / 1000);   // clamp after tab switches
  lastFrame = now;
  frameNow = now;

  if (mode === "rolling") {
    shot.simT = Math.min(shot.tEnd, shot.simT + dt * speed);
    evaluate(shot.simT);
    if (shot.simT >= shot.tEnd) { vel.fill(0); setMode("idle"); }
  }

  ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
  drawTable();
  drawTrails();
  drawFlashes(now);
  drawDisks();
  drawAim(now);
  if (mode !== "loading") updateHud();

  requestAnimationFrame(frame);
}

window.addEventListener("resize", resize);
resize();
LEVEL.disks.forEach((d, i) => { pos[2 * i] = d.x; pos[2 * i + 1] = d.y; });
requestAnimationFrame(frame);

if (typeof createEngine !== "function") {
  ui.status.textContent = "engine.js not found — build it with ./build_web.sh";
} else {
  createEngine().then((m) => { engine = m; newTable(); })
    .catch((err) => { ui.status.textContent = "Failed to load engine: " + err; console.error(err); });
}
