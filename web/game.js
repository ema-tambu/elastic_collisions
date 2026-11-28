// Elastic Collisions — disk football.
//
// Physics: the C++ engine (compiled to WebAssembly, see build_web.sh) solves a
// whole shot exactly, event by event, and returns the state at every collision.
// Between two events each disk moves in a straight line with constant friction
// deceleration a = mu*g, so the renderer evaluates the exact closed-form
// position at every frame — no time-stepping, no accumulated error. Goals are
// detected the same way: the exact instant the ball wholly crosses a goal line.
"use strict";

// ---------------------------------------------------------------------------
// Rules & pitch
// ---------------------------------------------------------------------------
const GOALS_TO_WIN = 3;

const PITCH = {
  halfW: 5,        // field is 10 x 6 m
  halfH: 3,
  goalHalf: 0.75,  // goal mouth 1.5 m
  goalDepth: 0.5,  // net depth (also the cushion width)
  postR: 0.06,
};
const G_ACC = 9.80665;
const BALL_R = 0.15;

// Tunable from the Settings panel (stored in localStorage, applied on a new match).
const DEFAULT_SETTINGS = {
  playerR: 0.25,     // player disk radius (m)
  playerM: 2.0,      // player disk mass (kg)
  ballM: 1.2,        // ball mass (kg)
  mu: 0.15,          // friction coefficient
  maxVelocity: 9,    // speed given by a 100 % kick (m/s)
};
const SETTINGS_KEY = "elastic-collisions-settings";

function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
    const out = { ...DEFAULT_SETTINGS };
    for (const k of Object.keys(out)) if (Number.isFinite(saved[k])) out[k] = saved[k];
    return out;
  } catch { return { ...DEFAULT_SETTINGS }; }
}
let settings = loadSettings();

// Kick-off formation for the left team (mirrored for the right team).
const FORMATION = [
  [-4.4, 0.0],               // keeper
  [-3.0, 1.3], [-3.0, -1.3], // defenders
  [-1.5, 0.7], [-1.5, -0.7], // forwards
];

const TEAMS = [
  { name: "Red",  side: -1, fill: "#e8604c", edge: "#8f2f22", trail: "#ff8a75" },
  { name: "Blue", side:  1, fill: "#4c8de8", edge: "#1f4e8f", trail: "#7fb3ff" },
];
const BALL_STYLE = { fill: "#f4f1ea", edge: "#9c978c", trail: "#ffffff" };

// Disk 0 is the ball, 1..5 Red, 6..10 Blue.
let DISKS = [];
function buildDisks() {
  DISKS = [{ team: -1, r: BALL_R, m: settings.ballM, home: [0, 0] }];
  TEAMS.forEach((team, t) => FORMATION.forEach(([x, y]) =>
    DISKS.push({ team: t, r: settings.playerR, m: settings.playerM, home: [-team.side * x, y] })));
}
buildDisks();
const N = DISKS.length;
let A_FRIC = settings.mu * G_ACC;

const ARROW_MAX = 2.0;       // arrow length (m, from the disk edge) at 100 % power
const DRAG_THRESHOLD = 6;    // px of movement that turns a press into a drag-shot
const PAUSE_AFTER_GOAL = 1200;  // ms before the kick-off formation comes back

// ---------------------------------------------------------------------------
// DOM
// ---------------------------------------------------------------------------
const canvas = document.getElementById("table");
const ctx = canvas.getContext("2d");
const el = (id) => document.getElementById(id);
const ui = {
  status: el("status"), info: el("engine-info"),
  score: [el("score-0"), el("score-1")], side: [el("side-0"), el("side-1")],
  time: el("stat-time"), events: el("stat-events"), energy: el("stat-energy"),
  skip: el("btn-skip"), trails: el("btn-trails"), reset: el("btn-reset"),
};

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
let engine = null;            // wasm module
let table = null;             // engine Table instance

// mode: loading | idle | aiming | rolling | pause (after a goal) | over
let mode = "loading";
let speed = 1;
let showTrails = true;

let score = [0, 0];
let turn = 0;                 // team to play
let kickoffTeam = 0;          // alternates between matches
let kickoffPending = true;    // next shot is a kick-off: it may not score directly
let banner = null;            // { title, sub, born, sticky }
let pauseUntil = 0;

const pos = new Float64Array(2 * N);   // [x0, y0, x1, y1, ...]
const vel = new Float64Array(2 * N);

let shot = null;              // { rec, stride, n, t0, tEnd, seg, simT, goal, goalShown, shooter }
let trails = [];              // per disk: [[x, y], ...] at events
let flashes = [];             // { x, y, r, born }
let frameNow = 0;             // timestamp of the frame being computed (rAF clock)

let aim = null;               // { disk, started, downX, downY, dragged, leftDisk, power, angle, dir }
let hover = -1;
let mouse = { x: 0, y: 0 };   // world coordinates
let view = { scale: 1, ox: 0, oy: 0, cssW: 0, cssH: 0, dpr: 1 };

// ---------------------------------------------------------------------------
// Engine setup
// ---------------------------------------------------------------------------
function buildTable() {
  if (table) table.delete();
  const { halfW: X, halfH: Y, goalHalf: G, goalDepth: D, postR } = PITCH;
  buildDisks();
  A_FRIC = settings.mu * G_ACC;
  table = new engine.Table(2 * X, 2 * Y, settings.maxVelocity, settings.mu, G_ACC);
  table.clearWalls();
  table.addWall(-X, Y, X, Y);
  table.addWall(-X, -Y, X, -Y);
  for (const s of [-1, 1]) {
    table.addWall(s * X, G, s * X, Y);            // side walls either side of the mouth
    table.addWall(s * X, -Y, s * X, -G);
    table.addWall(s * X, G, s * (X + D), G);      // the net: two sides and the back
    table.addWall(s * (X + D), G, s * (X + D), -G);
    table.addWall(s * (X + D), -G, s * X, -G);
    table.addPost(s * X, G, postR);               // posts cap the exposed wall ends
    table.addPost(s * X, -G, postR);
  }
  DISKS.forEach((d) => table.addDisk(d.home[0], d.home[1], d.r, d.m));
}

function kickoffFormation() {
  DISKS.forEach((d, i) => {
    table.setPosition(i, d.home[0], d.home[1]);
    pos[2 * i] = d.home[0]; pos[2 * i + 1] = d.home[1];
  });
  vel.fill(0);
  shot = null; trails = []; flashes = [];
  kickoffPending = true;
}

function newMatch() {
  if (!engine) return;
  buildTable();
  score = [0, 0];
  turn = kickoffTeam;
  kickoffTeam = 1 - kickoffTeam;
  banner = null; aim = null;
  kickoffFormation();
  setMode("idle");
}

function fire(diskIndex, power, angleDeg) {
  const t0 = performance.now();
  const rec = table.shoot(diskIndex, power, angleDeg);
  const ms = performance.now() - t0;
  const stride = 1 + 4 * N;
  const n = rec.length / stride;
  shot = { rec, stride, n, t0: rec[0], tEnd: rec[(n - 1) * stride] - rec[0],
           seg: 0, simT: 0, goal: findGoal(rec, stride, n), goalShown: false,
           shooter: DISKS[diskIndex].team, kickoff: kickoffPending };
  kickoffPending = false;
  trails = Array.from({ length: N }, (_, i) => [[rec[1 + 4 * i], rec[2 + 4 * i]]]);
  flashes = [];
  ui.info.textContent =
    `Last shot solved exactly by the C++ engine: ${n - 1} events, ` +
    `${shot.tEnd.toFixed(2)} s of motion, in ${ms.toFixed(2)} ms.`;
  setMode("rolling");
}

// First instant the ball is wholly over a goal line (|x| = halfW + r), found
// analytically on each straight segment between events. Right goal -> Red
// scores (team 0), left goal -> Blue (team 1); own goals count the same way.
function findGoal(rec, stride, n) {
  const line = PITCH.halfW + BALL_R;
  for (let k = 0; k < n; k++) {
    const b = k * stride;
    const x = rec[b + 1], vx = rec[b + 3], vy = rec[b + 4];
    const tRel = rec[b] - rec[0];
    if (Math.abs(x) >= line) return { time: tRel, team: x > 0 ? 0 : 1 };
    const v = Math.hypot(vx, vy);
    if (v === 0 || vx === 0) continue;
    const ux = vx / v;
    const span = Math.min(k + 1 < n ? rec[b + stride] - rec[b] : Infinity, v / A_FRIC);
    const xEnd = x + (v * span - 0.5 * A_FRIC * span * span) * ux;
    if (Math.abs(xEnd) >= line) {
      const dNeed = (Math.sign(xEnd) * line - x) / ux;          // path length to the line
      const disc = Math.max(0, v * v - 2 * A_FRIC * dNeed);
      return { time: tRel + dNeed / ((v + Math.sqrt(disc)) / 2), team: xEnd > 0 ? 0 : 1 };
    }
  }
  return null;
}

// Exact state at shot time `t` (seconds since the kick), written into pos/vel.
function evaluate(t) {
  const { rec, stride, n } = shot;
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
  const dt = rec[k * stride] - rec[(k - 1) * stride];
  for (let i = 0; i < N; i++) {
    const o = k * stride + 1 + 4 * i;
    const x = rec[o], y = rec[o + 1];
    const last = trails[i][trails[i].length - 1];
    if (Math.hypot(x - last[0], y - last[1]) > 1e-9) trails[i].push([x, y]);
    // exact velocity just before the event, propagated from the previous record
    const p = (k - 1) * stride + 1 + 4 * i;
    const pv = Math.hypot(rec[p + 2], rec[p + 3]);
    const vBefore = Math.max(0, pv - A_FRIC * dt);
    let bx = 0, by = 0;
    if (pv > 0) { bx = rec[p + 2] / pv * vBefore; by = rec[p + 3] / pv * vBefore; }
    if (Math.hypot(rec[o + 2] - bx, rec[o + 3] - by) > 1e-6) {
      flashes.push({ x, y, r: DISKS[i].r, born: frameNow });
    }
  }
}

function endOfShot() {
  vel.fill(0);
  const goal = shot.goal;
  if (goal && shot.kickoff) {
    // Foul: the ball went straight in from the kick-off. No goal; the other
    // team kicks off from the starting formation.
    turn = 1 - shot.shooter;
    pauseUntil = frameNow + PAUSE_AFTER_GOAL;
    setMode("pause");
  } else if (goal) {
    if (score[goal.team] >= GOALS_TO_WIN) {
      banner = { title: `${TEAMS[goal.team].name} wins`, sub: `${score[0]} – ${score[1]}`, born: frameNow, sticky: true };
      setMode("over");
    } else {
      turn = 1 - goal.team;                 // the team that conceded kicks off
      pauseUntil = frameNow + PAUSE_AFTER_GOAL;
      setMode("pause");
    }
  } else {
    turn = 1 - turn;
    setMode("idle");
  }
}

function scoreGoal(goal) {
  shot.goalShown = true;
  if (shot.kickoff) {
    banner = { title: "No goal", sub: `Straight in from the kick-off · ${TEAMS[1 - shot.shooter].name} kicks off`,
               born: frameNow, sticky: false };
    return;
  }
  score[goal.team]++;
  const own = shot.shooter !== goal.team ? " (own goal)" : "";
  banner = { title: "Goal", sub: `${TEAMS[goal.team].name}${own} · ${score[0]} – ${score[1]}`, born: frameNow, sticky: false };
}

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------
function toWorld(evt) {
  const rect = canvas.getBoundingClientRect();
  const px = evt.clientX - rect.left, py = evt.clientY - rect.top;
  return { x: (px - view.ox) / view.scale, y: -(py - view.oy) / view.scale, px, py };
}

// Disk of the team to play under the pointer (the ball can't be kicked directly).
function diskAt(x, y) {
  let best = -1, bestD = Infinity;
  for (let i = 0; i < N; i++) {
    if (DISKS[i].team !== turn) continue;
    const d = Math.hypot(x - pos[2 * i], y - pos[2 * i + 1]);
    if (d < DISKS[i].r + 0.08 && d < bestD) { best = i; bestD = d; }
  }
  return best;
}

function updateAim() {
  const i = aim.disk, cx = pos[2 * i], cy = pos[2 * i + 1], r = DISKS[i].r;
  const dx = mouse.x - cx, dy = mouse.y - cy, dist = Math.hypot(dx, dy);
  if (dist > r) aim.leftDisk = true;
  if (!aim.leftDisk || dist < 1e-9) {
    // just selected: the arrow pops out horizontally (towards the opponent's
    // goal) and waits for the mouse
    aim.dir = [-TEAMS[turn].side, 0];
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
  mouse = { x: w.x, y: w.y };
  if (mode === "aiming") {
    if (e.buttons && Math.hypot(w.px - aim.downX, w.py - aim.downY) > DRAG_THRESHOLD) aim.dragged = true;
    updateAim();
  } else if (mode === "idle") {
    hover = diskAt(w.x, w.y);
    canvas.style.cursor = hover >= 0 ? "pointer" : "default";
  }
});

canvas.addEventListener("pointerleave", () => { hover = -1; });

canvas.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  const w = toWorld(e);
  mouse = { x: w.x, y: w.y };
  if (mode === "idle") {
    const i = diskAt(w.x, w.y);
    if (i >= 0) { canvas.setPointerCapture(e.pointerId); startAim(i, w); }
  } else if (mode === "aiming") {
    updateAim();
    // a click back on the selected disk (before pulling the arrow out) deselects it
    if (!aim.leftDisk) cancelAim(); else releaseShot();
  }
});

canvas.addEventListener("pointerup", () => {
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
});

document.querySelectorAll(".speed button").forEach((b) => {
  b.addEventListener("click", () => {
    speed = parseFloat(b.dataset.speed);
    document.querySelectorAll(".speed button").forEach((o) => o.classList.toggle("active", o === b));
  });
});
ui.skip.addEventListener("click", skip);
ui.trails.addEventListener("click", toggleTrails);
ui.reset.addEventListener("click", () => {
  if (mode === "over" || score[0] + score[1] === 0 || confirm("Abandon this match and start a new one?")) newMatch();
});

// Settings panel: edits are previewed in the labels, applied with a new match.
const settingsForm = document.getElementById("settings-form");
const UNITS = { playerR: " m", playerM: " kg", ballM: " kg", mu: "", maxVelocity: " m/s" };

function showSettings(values) {
  for (const [k, v] of Object.entries(values)) {
    settingsForm.elements[k].value = v;
    settingsForm.querySelector(`output[data-for="${k}"]`).textContent = v + UNITS[k];
  }
}
settingsForm.addEventListener("input", (e) => {
  const k = e.target.name;
  if (k in UNITS) settingsForm.querySelector(`output[data-for="${k}"]`).textContent = e.target.value + UNITS[k];
});
settingsForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const next = {};
  for (const k of Object.keys(DEFAULT_SETTINGS)) next[k] = parseFloat(settingsForm.elements[k].value);
  const inMatch = score[0] + score[1] > 0 && mode !== "over";
  if (inMatch && !confirm("Applying the settings starts a new match. Continue?")) return;
  settings = next;
  try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings)); } catch { /* private mode */ }
  newMatch();
});
document.getElementById("settings-defaults").addEventListener("click", () => showSettings(DEFAULT_SETTINGS));
showSettings(settings);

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
  ui.reset.textContent = m === "over" ? "New match" : "Restart";
  if (m !== "idle") hover = -1;
  canvas.style.cursor = m === "aiming" ? "crosshair" : "default";
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------
const EXT_X = PITCH.halfW + PITCH.goalDepth;   // drawn extents (field + cushion)
const EXT_Y = PITCH.halfH + PITCH.goalDepth;

function resize() {
  const cssW = canvas.parentElement.clientWidth;
  const cssH = Math.min(cssW * EXT_Y / EXT_X, window.innerHeight * 0.72);
  const scale = Math.min(cssW / (2 * EXT_X), cssH / (2 * EXT_Y));
  const dpr = window.devicePixelRatio || 1;
  canvas.style.height = cssH + "px";
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  view = { scale, ox: cssW / 2, oy: cssH / 2, cssW, cssH, dpr };
}

// world -> CSS pixel helpers (y axis up in world, down on screen)
const sx = (x) => view.ox + x * view.scale;
const sy = (y) => view.oy - y * view.scale;
const sl = (l) => l * view.scale;

function rectW(x0, y0, x1, y1) {   // world rectangle -> canvas rect path
  ctx.rect(sx(Math.min(x0, x1)), sy(Math.max(y0, y1)), sl(Math.abs(x1 - x0)), sl(Math.abs(y1 - y0)));
}

function drawPitch() {
  const { halfW: X, halfH: Y, goalHalf: G, goalDepth: D, postR } = PITCH;
  ctx.fillStyle = "#14181d";
  ctx.fillRect(0, 0, view.cssW, view.cssH);

  // cushion
  roundRect(sx(-EXT_X), sy(EXT_Y), sl(2 * EXT_X), sl(2 * EXT_Y), sl(0.3));
  ctx.fillStyle = "#3b2a1e";
  ctx.fill();

  // felt
  const g = ctx.createRadialGradient(sx(0), sy(0), sl(0.5), sx(0), sy(0), sl(X * 1.2));
  g.addColorStop(0, "#2f8a55");
  g.addColorStop(1, "#1d6a3f");
  ctx.fillStyle = g;
  ctx.beginPath(); rectW(-X, -Y, X, Y); ctx.fill();

  // nets
  for (const s of [-1, 1]) {
    ctx.save();
    ctx.beginPath(); rectW(s * X, -G, s * (X + D), G); ctx.clip();
    ctx.fillStyle = "#1a4a31";
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let k = -20; k <= 20; k++) {
      const o = k * 0.12;
      ctx.moveTo(sx(s * X), sy(-G + o)); ctx.lineTo(sx(s * (X + D)), sy(-G + o + D));
      ctx.moveTo(sx(s * X), sy(G - o)); ctx.lineTo(sx(s * (X + D)), sy(G - o - D));
    }
    ctx.stroke();
    ctx.restore();
  }

  // markings
  ctx.strokeStyle = "rgba(255,255,255,0.22)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(sx(0), sy(Y)); ctx.lineTo(sx(0), sy(-Y));
  ctx.moveTo(sx(0.9), sy(0)); ctx.arc(sx(0), sy(0), sl(0.9), 0, Math.PI * 2);
  for (const s of [-1, 1]) {
    ctx.moveTo(sx(s * X), sy(1.6)); ctx.lineTo(sx(s * (X - 1.2)), sy(1.6));
    ctx.lineTo(sx(s * (X - 1.2)), sy(-1.6)); ctx.lineTo(sx(s * X), sy(-1.6));
  }
  ctx.stroke();
  // goal lines (brighter)
  ctx.strokeStyle = "rgba(255,255,255,0.5)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (const s of [-1, 1]) { ctx.moveTo(sx(s * X), sy(G)); ctx.lineTo(sx(s * X), sy(-G)); }
  ctx.stroke();

  // posts
  ctx.fillStyle = "#f4f1ea";
  for (const s of [-1, 1]) for (const t of [-1, 1]) {
    ctx.beginPath(); ctx.arc(sx(s * X), sy(t * G), Math.max(2.5, sl(postR)), 0, Math.PI * 2); ctx.fill();
  }
}

function styleOf(i) { return DISKS[i].team < 0 ? BALL_STYLE : TEAMS[DISKS[i].team]; }

function drawTrails() {
  if (!showTrails || !shot) return;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (let i = 0; i < N; i++) {
    const pts = trails[i];
    const cx = pos[2 * i], cy = pos[2 * i + 1];
    const last = pts[pts.length - 1];
    if (pts.length < 2 && Math.hypot(cx - last[0], cy - last[1]) < 1e-6) continue;
    ctx.strokeStyle = styleOf(i).trail;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = Math.max(1.5, sl(0.035));
    ctx.beginPath();
    ctx.moveTo(sx(pts[0][0]), sy(pts[0][1]));
    for (let k = 1; k < pts.length; k++) ctx.lineTo(sx(pts[k][0]), sy(pts[k][1]));
    ctx.lineTo(sx(cx), sy(cy));
    ctx.stroke();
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
  const canPlay = mode === "idle" || mode === "aiming";
  for (let i = 0; i < N; i++) {
    const d = DISKS[i], c = styleOf(i);
    const x = sx(pos[2 * i]), y = sy(pos[2 * i + 1]), r = sl(d.r);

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
    } else if (canPlay && d.team === turn && !aim) {
      // quiet marker on the disks of the team to play
      ctx.strokeStyle = "rgba(255,255,255,0.28)";
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(x, y, r + 3, 0, Math.PI * 2); ctx.stroke();
    }
  }
}

function powerColor(p) { return `hsl(${130 - 130 * p}, 85%, 58%)`; }   // green -> red

function drawAim(now) {
  if (mode !== "aiming" || !aim) return;
  const i = aim.disk, r = DISKS[i].r;
  const cx = pos[2 * i], cy = pos[2 * i + 1];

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

  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = Math.max(3, sl(0.06));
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

function drawBanner(now) {
  if (!banner) return;
  const age = now - banner.born;
  const life = 2200;
  if (!banner.sticky && age > life) { banner = null; return; }
  const fadeIn = Math.min(1, age / 180);
  const fadeOut = banner.sticky ? 1 : Math.min(1, (life - age) / 400);
  ctx.globalAlpha = Math.max(0, Math.min(fadeIn, fadeOut));
  const cx = view.ox, cy = view.oy;
  ctx.font = "650 30px system-ui, sans-serif";
  const w1 = ctx.measureText(banner.title).width;
  ctx.font = "500 15px system-ui, sans-serif";
  const w2 = ctx.measureText(banner.sub).width;
  const w = Math.max(w1, w2) + 56;
  ctx.fillStyle = "rgba(12,16,20,0.78)";
  roundRect(cx - w / 2, cy - 42, w, 84, 12); ctx.fill();
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#fff";
  ctx.font = "650 30px system-ui, sans-serif";
  ctx.fillText(banner.title, cx, cy - 11);
  ctx.fillStyle = "#b9c2cb";
  ctx.font = "500 15px system-ui, sans-serif";
  ctx.fillText(banner.sub, cx, cy + 22);
  ctx.globalAlpha = 1;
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
  for (let i = 0; i < N; i++) e += 0.5 * DISKS[i].m * (vel[2 * i] ** 2 + vel[2 * i + 1] ** 2);
  return e;
}

function updateHud() {
  ui.score[0].textContent = score[0];
  ui.score[1].textContent = score[1];
  const playing = mode === "idle" || mode === "aiming";
  ui.side[0].classList.toggle("to-play", playing && turn === 0);
  ui.side[1].classList.toggle("to-play", playing && turn === 1);
  ui.energy.textContent = kineticEnergy().toFixed(3) + " J";
  ui.time.textContent = shot ? shot.simT.toFixed(2) + " s" : "–";
  ui.events.textContent = shot ? `${shot.seg} / ${shot.n - 1}` : "–";

  const team = TEAMS[turn].name;
  if (mode === "idle") ui.status.textContent = kickoffPending
    ? `${team} to kick off — a goal straight from the kick-off doesn't count`
    : `${team} to play — pick one of your disks`;
  else if (mode === "aiming") {
    ui.status.textContent = aim.leftDisk
      ? `${team} aiming — power ${Math.round(aim.power * 100)}%, ${((aim.angle + 360) % 360).toFixed(1)}° · click to shoot`
      : "Move the mouse out of the disk to aim · click the disk again to cancel";
  } else if (mode === "rolling") ui.status.textContent = `Rolling at ${speed}× — Space to skip`;
  else if (mode === "pause") ui.status.textContent = `Kick-off: ${team}`;
  else if (mode === "over") ui.status.textContent = `Full time — ${TEAMS[score[0] > score[1] ? 0 : 1].name} wins ${score[0]}–${score[1]}`;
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
    if (shot.goal && !shot.goalShown && shot.simT >= shot.goal.time) scoreGoal(shot.goal);
    if (shot.simT >= shot.tEnd) endOfShot();
  } else if (mode === "pause" && now >= pauseUntil) {
    kickoffFormation();
    setMode("idle");
  }

  ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
  drawPitch();
  drawTrails();
  drawFlashes(now);
  drawDisks();
  drawAim(now);
  drawBanner(now);
  if (mode !== "loading") updateHud();

  requestAnimationFrame(frame);
}

window.addEventListener("resize", resize);
resize();
DISKS.forEach((d, i) => { pos[2 * i] = d.home[0]; pos[2 * i + 1] = d.home[1]; });
requestAnimationFrame(frame);

if (typeof createEngine !== "function") {
  ui.status.textContent = "engine.js not found — build it with ./build_web.sh";
} else {
  createEngine().then((m) => { engine = m; newMatch(); })
    .catch((err) => { ui.status.textContent = "Failed to load engine: " + err; console.error(err); });
}
