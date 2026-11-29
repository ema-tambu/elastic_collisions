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
let userSettings = loadSettings();
let settings = userSettings;      // in force for the current match (the AI plays with the defaults)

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
  skip: el("btn-skip"), trails: el("btn-trails"), reset: el("btn-reset"), sound: el("btn-sound"),
  opponent: el("opponent"), humanSide: el("human-side"), tag: [el("tag-0"), el("tag-1")],
};

// ---------------------------------------------------------------------------
// Sound: collisions are synthesised with Web Audio (no audio files). Disk on
// disk is a short hard "clack", a disk on the wooden cushion a low thud, a
// disk on a post a thin metallic tick. Loudness follows the impact speed.
// ---------------------------------------------------------------------------
const SOUND_KEY = "elastic-collisions-sound";
const sound = {
  on: (() => { try { return localStorage.getItem(SOUND_KEY) !== "off"; } catch { return true; } })(),
  ctx: null, out: null, noise: null,
  quiet: false,           // set while skipping to the end of a shot
  frameCount: 0,          // sounds started in the current frame (caps bursts)
};

// Browsers only allow audio after a user gesture: called from input handlers.
function unlockAudio() {
  if (!sound.on) return;
  if (!sound.ctx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    sound.ctx = new AC();
    const comp = sound.ctx.createDynamicsCompressor();
    sound.out = sound.ctx.createGain();
    sound.out.gain.value = 0.8;
    sound.out.connect(comp).connect(sound.ctx.destination);
    const len = Math.round(sound.ctx.sampleRate * 0.25);
    sound.noise = sound.ctx.createBuffer(1, len, sound.ctx.sampleRate);
    const data = sound.noise.getChannelData(0);
    for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
  }
  if (sound.ctx.state === "suspended") sound.ctx.resume();
}

function envGain(t, peak, decay) {
  const g = sound.ctx.createGain();
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(peak, t + 0.002);
  g.gain.exponentialRampToValueAtTime(0.0001, t + decay);
  g.connect(sound.out);
  return g;
}

function tone(t, type, f0, f1, peak, decay) {
  const o = sound.ctx.createOscillator();
  o.type = type;
  o.frequency.setValueAtTime(f0, t);
  o.frequency.exponentialRampToValueAtTime(f1, t + decay);
  o.connect(envGain(t, peak, decay));
  o.start(t); o.stop(t + decay + 0.02);
}

function noiseBurst(t, filter, freq, q, peak, decay) {
  const src = sound.ctx.createBufferSource();
  src.buffer = sound.noise;
  src.playbackRate.value = 0.9 + 0.2 * Math.random();
  const f = sound.ctx.createBiquadFilter();
  f.type = filter; f.frequency.value = freq; f.Q.value = q;
  src.connect(f).connect(envGain(t, peak, decay));
  src.start(t); src.stop(t + decay + 0.02);
}

// kind: "disk" | "wall" | "post"; impact: speed change (m/s); light: ball involved
function playHit(kind, impact, light) {
  if (!sound.on || sound.quiet || !sound.ctx || sound.ctx.state !== "running") return;
  if (impact < 0.05 || sound.frameCount >= 4) return;
  sound.frameCount++;
  const v = Math.min(1, impact / settings.maxVelocity);
  const amp = 0.08 + 0.9 * Math.pow(v, 0.75);
  const t = sound.ctx.currentTime + 0.005;
  const detune = 0.94 + 0.12 * Math.random();
  if (kind === "disk") {
    const f = (light ? 1500 : 1150) * detune;          // the light ball clicks higher
    noiseBurst(t, "bandpass", 2 * f, 1.2, 0.55 * amp, 0.035);
    tone(t, "triangle", f, f * 0.8, 0.45 * amp, 0.06);
  } else if (kind === "wall") {
    tone(t, "sine", 170 * detune, 85, 0.9 * amp, 0.14);
    noiseBurst(t, "lowpass", 900, 0.7, 0.45 * amp, 0.05);
  } else {
    tone(t, "sine", 2400 * detune, 2300, 0.22 * amp, 0.25);
    tone(t, "sine", 3700 * detune, 3600, 0.12 * amp, 0.16);
    noiseBurst(t, "highpass", 5000, 0.7, 0.2 * amp, 0.015);
  }
}

function setSound(on) {
  sound.on = on;
  try { localStorage.setItem(SOUND_KEY, on ? "on" : "off"); } catch { /* private mode */ }
  ui.sound.classList.toggle("active", on);
  ui.sound.setAttribute("aria-pressed", String(on));
  if (on) unlockAudio();
  else if (sound.ctx) sound.ctx.suspend();
}

// ---------------------------------------------------------------------------
// Opponent: another person on the same screen, or the trained AI (ai.js).
// ---------------------------------------------------------------------------
const OPPONENT_KEY = "elastic-collisions-opponent";
let opponent = (() => {
  try {
    const o = JSON.parse(localStorage.getItem(OPPONENT_KEY) || "{}");
    return { level: o.level && o.level !== "human" ? "best" : "human", humanTeam: o.humanTeam === 1 ? 1 : 0 };
  } catch { return { level: "human", humanTeam: 0 }; }
})();
let aiPlays = [false, false];  // per team, for the current match
let aiNet = null;              // network of the current match's AI, once loaded
let aiError = null;
let matchId = 0;
// The AI's move is shown like a human one: the chosen disk lights up, the
// arrow grows to the chosen power, then it shoots (ms).
const AI_THINK = 450, AI_GROW = 550, AI_HOLD = 300;

const vsAI = () => opponent.level !== "human";
function teamName(t) {
  if (!vsAI()) return TEAMS[t].name;
  return `${TEAMS[t].name} (${aiPlays[t] ? "AI" : "you"})`;
}
function winnerTitle(t) {
  if (!vsAI()) return `${TEAMS[t].name} wins`;
  return aiPlays[t] ? "The AI wins" : "You win";
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
let engine = null;            // wasm module
let table = null;             // engine Table instance
let aiTable = null;           // a second one the AI tries its kicks on
let aiSearch = null;          // the AI's search in progress (a generator)

// mode: loading | idle | aiming | ai (the AI aims) | rolling | pause (after a goal) | over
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
let touchUI = matchMedia("(pointer: coarse)").matches;   // updated by the last pointer used
let mouse = { x: 0, y: 0 };   // world coordinates
// The pitch is drawn in a "virtual" landscape frame (vw x vh CSS px). On a
// portrait phone that frame is rotated by 90 degrees onto the canvas, so the
// pitch runs top to bottom (Red defends the bottom goal).
let view = { scale: 1, ox: 0, oy: 0, cssW: 0, cssH: 0, vw: 0, vh: 0, dpr: 1, rot: false };

// ---------------------------------------------------------------------------
// Engine setup
// ---------------------------------------------------------------------------
function makeEngineTable() {
  const { halfW: X, halfH: Y, goalHalf: G, goalDepth: D, postR } = PITCH;
  const t = new engine.Table(2 * X, 2 * Y, settings.maxVelocity, settings.mu, G_ACC);
  t.clearWalls();
  t.addWall(-X, Y, X, Y);
  t.addWall(-X, -Y, X, -Y);
  for (const s of [-1, 1]) {
    t.addWall(s * X, G, s * X, Y);            // side walls either side of the mouth
    t.addWall(s * X, -Y, s * X, -G);
    t.addWall(s * X, G, s * (X + D), G);      // the net: two sides and the back
    t.addWall(s * (X + D), G, s * (X + D), -G);
    t.addWall(s * (X + D), -G, s * X, -G);
    t.addPost(s * X, G, postR);               // posts cap the exposed wall ends
    t.addPost(s * X, -G, postR);
  }
  DISKS.forEach((d) => t.addDisk(d.home[0], d.home[1], d.r, d.m));
  return t;
}

function buildTable() {
  if (table) table.delete();
  if (aiTable) { aiTable.delete(); aiTable = null; }
  buildDisks();
  A_FRIC = settings.mu * G_ACC;
  table = makeEngineTable();
  if (vsAI()) aiTable = makeEngineTable();      // the AI's scratch table for its lookahead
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
  const id = ++matchId;
  aiPlays = [0, 1].map((t) => vsAI() && t !== opponent.humanTeam);
  aiNet = null; aiError = null;
  if (vsAI()) {
    AI.load(opponent.level)
      .then((net) => { if (id === matchId) aiNet = net; })
      .catch((err) => { if (id === matchId) aiError = err; console.error(err); });
  }
  settings = vsAI() ? { ...DEFAULT_SETTINGS } : userSettings;
  buildTable();
  score = [0, 0];
  turn = kickoffTeam;
  kickoffTeam = 1 - kickoffTeam;
  banner = null; aim = null; aiSearch = null;
  kickoffFormation();
  setMode("idle");
  updateTags();
}

// The network sees the pitch as the team to play: own disks, the opponent's,
// the ball, normalised, x mirrored for Blue so that it always attacks +x;
// plus a kick-off flag. Same as observe() in rl/football.py.
function observeAt(p, team, kickoff) {
  const s = team === 0 ? 1 : -1, ex = PITCH.halfW + PITCH.goalDepth, ey = PITCH.halfH;
  const P = FORMATION.length;
  const order = [];
  for (let k = 0; k < P; k++) order.push(1 + P * team + k);
  for (let k = 0; k < P; k++) order.push(1 + P * (1 - team) + k);
  order.push(0);
  const obs = new Float32Array(2 * order.length + 1);
  order.forEach((i, k) => { obs[2 * k] = s * p[2 * i] / ex; obs[2 * k + 1] = p[2 * i + 1] / ey; });
  obs[obs.length - 1] = kickoff ? 1 : 0;
  return obs;
}
const observe = (team) => observeAt(pos, team, kickoffPending);

// One kick on the AI's scratch table, in the canonical frame (the kicking team
// sits in Red's slots and attacks +x). Same rules as a real kick.
function aiSimulate(world, kickoff, player, power, angle) {
  for (let i = 0; i < N; i++) aiTable.setPosition(i, world[2 * i], world[2 * i + 1]);
  const rec = aiTable.shoot(1 + player, power, angle);
  const stride = 1 + 4 * N, n = rec.length / stride;
  const goal = findGoal(rec, stride, n);
  if (goal) return kickoff ? { foul: true } : { goal: goal.team };
  let missed = true;
  for (let k = 0; k < n && missed; k++) missed = rec[k * stride + 3] === 0 && rec[k * stride + 4] === 0;
  const st = aiTable.state(), p = new Float64Array(2 * N);
  for (let i = 0; i < N; i++) { p[2 * i] = st[1 + 4 * i]; p[2 * i + 1] = st[2 + 4 * i]; }
  return { goal: null, obs: observeAt(p, 1, false), missed };
}

function startAiMove(now) {
  const obs = observe(turn);
  const home = new Float64Array(2 * N);
  DISKS.forEach((d, i) => { home[2 * i] = d.home[0]; home[2 * i + 1] = d.home[1]; });
  const foulValue = -AI.vTrue(aiNet, observeAt(home, 1, true));   // the opponent kicks off
  aiSearch = { gen: AI.search(aiNet, obs, aiSimulate, foulValue, performance.now() + AI_MAX_SEARCH),
               obs, t0: now, team: turn };
  aim = null;
  setMode("ai");
}

const AI_BUDGET = 12;         // ms of search per frame: the page stays responsive
const AI_MAX_SEARCH = 8000;   // ms: on slow devices the AI then plays its best kick so far

function stepAiMove(now) {
  if (aiSearch) {
    const t = performance.now();
    let r;
    do r = aiSearch.gen.next(); while (!r.done && performance.now() - t < AI_BUDGET);
    if (!r.done) return;
    const { obs, team, t0 } = aiSearch;
    aiSearch = null;
    const [player, power, canonical] = r.value.kick;
    const disk = 1 + FORMATION.length * team + player;
    const angle = team === 0 ? canonical : ((180 - canonical) % 360 + 360) % 360;
    const rad = angle * Math.PI / 180;
    // the animation starts now; time already spent searching counts as thinking
    const start = now - Math.min(now - t0, AI_THINK);
    aim = { disk, started: start, downX: 0, downY: 0, dragged: false, leftDisk: false,
            power: 0, angle, dir: [Math.cos(rad), Math.sin(rad)], ai: { power, t0: start } };
    if (window.AI_LOG) window.AI_LOG.push({ turn: team, kickoff: kickoffPending, pos: Array.from(pos),
      obs: Array.from(obs), kick: [player, power, canonical], disk, power, angle, sims: r.value.sims });
  }
  const t = now - aim.ai.t0;
  const g = Math.min(1, Math.max(0, (t - AI_THINK) / AI_GROW));
  aim.leftDisk = t >= AI_THINK;
  aim.power = aim.ai.power * (1 - Math.pow(1 - g, 3));
  if (t >= AI_THINK + AI_GROW + AI_HOLD) {
    const { disk, angle } = aim, power = aim.ai.power;
    aim = null;
    fire(disk, power, angle);
  }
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

// Called once when playback crosses event k: extend trails, flash the disks
// whose velocity jumped (i.e. took part in the collision) and play its sound.
// Two disks jump in a disk-disk collision, one against a wall or a post.
function onEvent(k) {
  const { rec, stride } = shot;
  const dt = rec[k * stride] - rec[(k - 1) * stride];
  const hit = [];                                    // [disk, |Δv|]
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
    const dv = Math.hypot(rec[o + 2] - bx, rec[o + 3] - by);
    if (dv > 1e-6) {
      flashes.push({ x, y, r: DISKS[i].r, born: frameNow });
      hit.push([i, dv]);
    }
  }
  if (hit.length >= 2) {
    playHit("disk", Math.max(...hit.map((h) => h[1])), hit.some((h) => h[0] === 0));
  } else if (hit.length === 1) {
    const [i, dv] = hit[0], o = k * stride + 1 + 4 * i;
    const { halfW: X, goalHalf: G, postR } = PITCH;
    const onPost = [-1, 1].some((s) => [-1, 1].some((t) =>
      Math.hypot(rec[o] - s * X, rec[o + 1] - t * G) < DISKS[i].r + postR + 1e-3));
    playHit(onPost ? "post" : "wall", dv, i === 0);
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
      banner = { title: winnerTitle(goal.team), sub: `${score[0]} – ${score[1]}`, born: frameNow, sticky: true };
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
    banner = { title: "No goal", sub: `Straight in from the kick-off · ${teamName(1 - shot.shooter)} kicks off`,
               born: frameNow, sticky: false };
    return;
  }
  score[goal.team]++;
  const own = shot.shooter !== goal.team ? " (own goal)" : "";
  banner = { title: "Goal", sub: `${teamName(goal.team)}${own} · ${score[0]} – ${score[1]}`, born: frameNow, sticky: false };
}

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------
// virtual frame <-> canvas CSS pixels
const toScreen = (vx, vy) => (view.rot ? [vy, view.cssH - vx] : [vx, vy]);
const fromScreen = (px, py) => (view.rot ? [view.cssH - py, px] : [px, py]);

// Pointer -> world coordinates. Works outside the canvas too, so the aim can go
// past the edge of the pitch (full power next to a wall).
function toWorld(evt) {
  const rect = canvas.getBoundingClientRect();
  const px = evt.clientX - rect.left, py = evt.clientY - rect.top;
  const [vx, vy] = fromScreen(px, py);
  return { x: (vx - view.ox) / view.scale, y: -(vy - view.oy) / view.scale, px, py };
}

// Disk of the team to play under the pointer (the ball can't be kicked directly).
// A finger is less precise than a mouse: touches get a wider margin (~22 px).
function diskAt(x, y, pointerType = "mouse") {
  const slop = pointerType === "mouse" ? 0.08 : Math.max(0.08, 22 / view.scale);
  let best = -1, bestD = Infinity;
  for (let i = 0; i < N; i++) {
    if (DISKS[i].team !== turn) continue;
    const d = Math.hypot(x - pos[2 * i], y - pos[2 * i + 1]);
    if (d < DISKS[i].r + slop && d < bestD) { best = i; bestD = d; }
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
const humanToPlay = () => mode === "idle" && !aiPlays[turn];

const INTERACTIVE = "button, input, select, textarea, summary, label, a, details";

function releaseShot() {
  if (!aim) return;
  if (aim.power < 0.01) { cancelAim(); return; }
  const { disk, power, angle } = aim;
  aim = null;
  fire(disk, power, angle);
}

// Mouse: click a disk, move, click again (anywhere, also off the pitch) to
// shoot; or press, drag and release. Touch: tap a disk, then put a finger
// down, adjust and lift to shoot; or drag straight from the disk. Releasing
// on the disk itself (no power) cancels.
window.addEventListener("pointermove", (e) => {
  const w = toWorld(e);
  mouse = { x: w.x, y: w.y };
  if (mode === "aiming") {
    if (e.buttons && Math.hypot(w.px - aim.downX, w.py - aim.downY) > DRAG_THRESHOLD) aim.dragged = true;
    updateAim();
  } else if (humanToPlay() && e.target === canvas && e.pointerType === "mouse") {
    hover = diskAt(w.x, w.y);
    canvas.style.cursor = hover >= 0 ? "pointer" : "default";
  }
});

canvas.addEventListener("pointerleave", () => { hover = -1; });

window.addEventListener("pointerdown", (e) => {
  unlockAudio();
  touchUI = e.pointerType !== "mouse";
  if (e.button !== 0) return;
  const onCanvas = e.target === canvas;
  if (!onCanvas && (mode !== "aiming" || e.target.closest?.(INTERACTIVE))) return;
  const w = toWorld(e);
  mouse = { x: w.x, y: w.y };
  if (humanToPlay() && onCanvas) {
    const i = diskAt(w.x, w.y, e.pointerType);
    if (i >= 0) { canvas.setPointerCapture(e.pointerId); startAim(i, w); }
  } else if (mode === "aiming") {
    updateAim();
    if (e.pointerType === "mouse") {
      // a click back on the selected disk (before pulling the arrow out) deselects it
      if (!aim.leftDisk) cancelAim(); else releaseShot();
    } else {
      if (onCanvas) canvas.setPointerCapture(e.pointerId);
      aim.dragged = true;                     // the shot goes when the finger lifts
    }
  }
});

window.addEventListener("pointerup", () => {
  if (mode === "aiming" && aim.dragged) { updateAim(); releaseShot(); }
});

window.addEventListener("pointercancel", () => {
  if (mode === "aiming" && aim.dragged) cancelAim();
});

window.addEventListener("contextmenu", (e) => {
  if (mode === "aiming") { e.preventDefault(); cancelAim(); }
});

window.addEventListener("keydown", (e) => {
  unlockAudio();
  if (e.target instanceof HTMLButtonElement && (e.key === " " || e.key === "Enter")) return;
  if (e.key === "Escape" && mode === "aiming") cancelAim();
  else if (e.key === " " && mode === "rolling") { e.preventDefault(); skip(); }
  else if (e.key === "t" || e.key === "T") toggleTrails();
  else if (e.key === "m" || e.key === "M") setSound(!sound.on);
});

document.querySelectorAll(".speed button").forEach((b) => {
  b.addEventListener("click", () => {
    speed = parseFloat(b.dataset.speed);
    document.querySelectorAll(".speed button").forEach((o) => o.classList.toggle("active", o === b));
  });
});
ui.skip.addEventListener("click", skip);
ui.trails.addEventListener("click", toggleTrails);
ui.sound.addEventListener("click", () => setSound(!sound.on));
setSound(sound.on);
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
  userSettings = next;
  try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(userSettings)); } catch { /* private mode */ }
  newMatch();
});
document.getElementById("settings-defaults").addEventListener("click", () => showSettings(DEFAULT_SETTINGS));
showSettings(userSettings);

// Opponent and side pickers: a change starts a new match.
function updateTags() {
  [0, 1].forEach((t) => { ui.tag[t].textContent = vsAI() ? (aiPlays[t] ? "AI" : "you") : ""; });
  ui.side.forEach((s) => s.classList.toggle("vs-ai", vsAI()));
  ui.humanSide.hidden = !vsAI();
}
function setOpponent(next) {
  const inMatch = score[0] + score[1] > 0 && mode !== "over";
  if (inMatch && !confirm("This starts a new match. Continue?")) {
    ui.opponent.value = opponent.level; ui.humanSide.value = String(opponent.humanTeam);
    return;
  }
  opponent = next;
  try { localStorage.setItem(OPPONENT_KEY, JSON.stringify(opponent)); } catch { /* private mode */ }
  newMatch();
  updateTags();
}
ui.opponent.value = opponent.level;
ui.humanSide.value = String(opponent.humanTeam);
ui.opponent.addEventListener("change", () => setOpponent({ ...opponent, level: ui.opponent.value }));
ui.humanSide.addEventListener("change", () => setOpponent({ ...opponent, humanTeam: +ui.humanSide.value }));
updateTags();

function skip() {
  if (mode !== "rolling") return;
  shot.simT = shot.tEnd;
  sound.quiet = true;
  evaluate(shot.tEnd);   // cross all remaining events now (completes the trails)…
  sound.quiet = false;
  flashes = [];          // …without a burst of collision flashes or sounds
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
  document.documentElement.classList.toggle("aiming", m === "aiming");   // no page scroll while aiming
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------
const EXT_X = PITCH.halfW + PITCH.goalDepth;   // drawn extents (field + cushion)
const EXT_Y = PITCH.halfH + PITCH.goalDepth;

function resize() {
  const cssW = canvas.parentElement.clientWidth;
  const H = window.innerHeight;
  const rot = H > 1.15 * window.innerWidth && cssW < 700;          // portrait phone / tablet
  const cssH = rot ? Math.min(cssW * EXT_X / EXT_Y, H * 0.8)
                   : Math.min(cssW * EXT_Y / EXT_X, H * (H < 520 ? 0.88 : 0.72));
  const vw = rot ? cssH : cssW, vh = rot ? cssW : cssH;
  const scale = Math.min(vw / (2 * EXT_X), vh / (2 * EXT_Y));
  const dpr = window.devicePixelRatio || 1;
  canvas.style.height = cssH + "px";
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  view = { scale, ox: vw / 2, oy: vh / 2, cssW, cssH, vw, vh, dpr, rot };
}

// Pitch drawing uses the virtual frame; text is drawn upright in screen space.
function worldTransform() {
  const d = view.dpr;
  if (view.rot) ctx.setTransform(0, -d, d, 0, 0, d * view.cssH);
  else ctx.setTransform(d, 0, 0, d, 0, 0);
}
function screenTransform() { ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0); }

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
  ctx.fillRect(0, 0, view.vw, view.vh);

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
  const canPlay = humanToPlay() || mode === "aiming";
  for (let i = 0; i < N; i++) {
    const d = DISKS[i], c = styleOf(i);
    const x = sx(pos[2 * i]), y = sy(pos[2 * i + 1]), r = sl(d.r);

    // light from the top left of the screen, also when the pitch is rotated
    const [shx, shy] = view.rot ? [-0.16 * r, 0.12 * r] : [0.12 * r, 0.16 * r];
    ctx.fillStyle = "rgba(0,0,0,0.28)";
    ctx.beginPath(); ctx.arc(x + shx, y + shy, r, 0, Math.PI * 2); ctx.fill();

    const [hlx, hly] = view.rot ? [0.4 * r, -0.35 * r] : [-0.35 * r, -0.4 * r];
    const g = ctx.createRadialGradient(x + hlx, y + hly, r * 0.1, x, y, r);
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
  if ((mode !== "aiming" && mode !== "ai") || !aim) return;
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
    // upright label just past the arrow tip, kept inside the canvas
    const label = `${Math.round(aim.power * 100)}%  ·  ${((aim.angle + 360) % 360).toFixed(0)}°`;
    screenTransform();
    ctx.font = "600 13px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const [px, py] = toScreen(sx(x1), sy(y1));
    const [dx, dy] = view.rot ? [-uy, -ux] : [ux, -uy];       // arrow direction on screen
    const w = ctx.measureText(label).width + 14;
    const tx = Math.min(view.cssW - w / 2 - 4, Math.max(w / 2 + 4, px + dx * (w / 2 + 12)));
    const ty = Math.min(view.cssH - 15, Math.max(15, py + dy * 22));
    ctx.fillStyle = "rgba(10,14,18,0.7)";
    roundRect(tx - w / 2, ty - 11, w, 22, 6); ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.fillText(label, tx, ty);
    worldTransform();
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
  screenTransform();
  const cx = view.cssW / 2, cy = view.cssH / 2;
  const k = Math.min(1, view.cssW / 440);                  // smaller on narrow screens
  const big = `650 ${Math.round(30 * k)}px system-ui, sans-serif`;
  const small = `500 ${Math.max(12, Math.round(15 * k))}px system-ui, sans-serif`;
  ctx.font = big;
  const w1 = ctx.measureText(banner.title).width;
  ctx.font = small;
  const w2 = ctx.measureText(banner.sub).width;
  const w = Math.min(view.cssW - 12, Math.max(w1, w2) + 56 * k);
  ctx.fillStyle = "rgba(12,16,20,0.78)";
  roundRect(cx - w / 2, cy - 42 * k, w, 84 * k, 12); ctx.fill();
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#fff";
  ctx.font = big;
  ctx.fillText(banner.title, cx, cy - 11 * k);
  ctx.fillStyle = "#b9c2cb";
  ctx.font = small;
  ctx.fillText(banner.sub, cx, cy + 22 * k, view.cssW - 24);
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
  const playing = mode === "idle" || mode === "aiming" || mode === "ai";
  ui.side[0].classList.toggle("to-play", playing && turn === 0);
  ui.side[1].classList.toggle("to-play", playing && turn === 1);
  ui.energy.textContent = kineticEnergy().toFixed(3) + " J";
  ui.time.textContent = shot ? shot.simT.toFixed(2) + " s" : "–";
  ui.events.textContent = shot ? `${shot.seg} / ${shot.n - 1}` : "–";

  const team = teamName(turn);
  if (mode === "idle" && aiPlays[turn]) ui.status.textContent = aiError
    ? "Could not load the AI — check the connection and press Restart" : `${team} is loading…`;
  else if (mode === "ai") ui.status.textContent = aim && aim.leftDisk
    ? `${team} shoots — power ${Math.round(aim.ai.power * 100)}%, ${aim.angle.toFixed(0)}°` : `${team} is thinking…`;
  else if (mode === "idle") ui.status.textContent = kickoffPending
    ? `${team} to kick off — a goal straight from the kick-off doesn't count`
    : `${team} to play — ${touchUI ? "tap" : "pick"} one of your disks`;
  else if (mode === "aiming") {
    const p = `power ${Math.round(aim.power * 100)}%, ${((aim.angle + 360) % 360).toFixed(1)}°`;
    ui.status.textContent = touchUI
      ? (aim.leftDisk && aim.dragged ? `${team} aiming — ${p} · lift to shoot`
                                     : "Touch and drag to aim, lift to shoot · back on the disk cancels")
      : (aim.leftDisk ? `${team} aiming — ${p} · click to shoot`
                      : "Move the mouse out of the disk to aim · click the disk again to cancel");
  } else if (mode === "rolling") ui.status.textContent = `Rolling at ${speed}× — Space to skip`;
  else if (mode === "pause") ui.status.textContent = `Kick-off: ${team}`;
  else if (mode === "over") ui.status.textContent = `Full time — ${winnerTitle(score[0] > score[1] ? 0 : 1)} ${score[0]}–${score[1]}`;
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
  } else if (mode === "idle" && aiPlays[turn] && aiNet) {
    startAiMove(now);
  } else if (mode === "ai") {
    stepAiMove(now);
  }

  sound.frameCount = 0;
  worldTransform();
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
