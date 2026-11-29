// Trained opponent for the "vs AI" mode.
//
// Two networks trained by self-play PPO (rl/ in the repository), both
// 23 inputs -> tanh 256 -> tanh 256 -> output:
//   policy  145 logits: which disk (5), power (20 steps of 5 %), angle (120
//           steps of 3 degrees), i.e. which kicks look promising;
//   value   how good a position is for the team to play.
// The AI doesn't just play the policy's favourite kick: it tries candidate
// kicks on a scratch copy of the exact engine and keeps the best outcome
// (lookahead search, as rl/search.py):
//   1. candidates: shots through the ball at the goal (centre and corners,
//      each own disk, several powers) + the policy's 160 most likely kicks;
//      the best few are re-tried with finer angles and powers;
//   2. a kick that scores wins; otherwise the position it leaves is scored
//      by the value network, from the opponent's side;
//   3. if nothing scores, the 24 best kicks are checked against every reply
//      of the opponent (its own steps 1-2): the AI keeps the kick that leaves
//      the opponent the least, ideally no open shot at all.
// Goals: the first scoring kick that also scores with the angle moved by
// +-0.1 degrees (robust to the rounding of the positions).
// Kick-off: always the same position, so the kick is precomputed (KICKOFF):
// one that touches the ball and leaves no open shot even to a much deeper
// search (see rl/search.py).
// Weights come from rl/export_web.py: float32, policy then value, each layer
// W b with W stored [in][out].
"use strict";

const AI = (() => {
  let manifest = null;
  const cache = {};                    // level -> Promise<network>

  async function loadManifest() {
    if (!manifest) manifest = await (await fetch("ai/models.json")).json();
    return manifest;
  }

  async function fetchNet(level) {
    const m = await loadManifest();
    const buf = await (await fetch("ai/" + m.levels[level].file)).arrayBuffer();
    const w = new Float32Array(buf);
    let o = 0;
    const read = (shape) => shape.map(([nIn, nOut]) => {
      const W = w.subarray(o, o += nIn * nOut);
      const b = w.subarray(o, o += nOut);
      return { nIn, nOut, W, b };
    });
    const policy = read(m.shape), value = read(m.value_shape);
    if (o !== w.length) throw new Error(`ai/${m.levels[level].file}: unexpected size`);
    return { policy, value, dims: m.action_dims };
  }

  function load(level) {
    if (!cache[level]) cache[level] = fetchNet(level).catch((e) => { delete cache[level]; throw e; });
    return cache[level];
  }

  // MLP forward in double precision (like the numpy reference)
  function forward(layers, obs) {
    let h = Float64Array.from(obs);
    layers.forEach(({ nIn, nOut, W, b }, k) => {
      const out = Float64Array.from(b);
      for (let i = 0; i < nIn; i++) {
        const x = h[i], row = i * nOut;
        if (x !== 0) for (let j = 0; j < nOut; j++) out[j] += x * W[row + j];
      }
      if (k < layers.length - 1) for (let j = 0; j < nOut; j++) out[j] = Math.tanh(out[j]);
      h = out;
    });
    return h;
  }

  // logits of the three action heads
  function logits(net, obs) {
    const h = forward(net.policy, obs), heads = [];
    let o = 0;
    for (const n of net.dims) { heads.push(h.subarray(o, o + n)); o += n; }
    return heads;
  }

  const argmax = (z) => z.reduce((best, v, i) => (v > z[best] ? i : best), 0);

  // The policy's favourite kick: [disk 0..4, power idx, angle idx]
  function act(net, obs) { return logits(net, obs).map(argmax); }

  // ---------------------------------------------------------------------
  // Lookahead search
  // ---------------------------------------------------------------------
  const P = { topK: 160, refine: 6, width: 24, miss: 0.1 };
  const SX = 5.5, SY = 3, HALF_W = 5, CONTACT = 0.15 + 0.25;   // obs scale; ball + player radius
  const SHAPING = 0.1, FIELD_LEN = 10;
  const DEG = 180 / Math.PI;
  const mod360 = (x) => ((x % 360) + 360) % 360;
  const KICKOFF = [4, 1.0, 3.0];                                // disk, power, canonical angle

  // value of the position for the team to play (shaping removed, see rl/env.py)
  function vTrue(net, obs) {
    const bx = obs[20] * SX, by = obs[21] * SY;
    return forward(net.value, obs)[0] - SHAPING * Math.sqrt((bx - HALF_W) ** 2 + by * by) / FIELD_LEN;
  }

  // canonical observation -> positions [x0, y0, ...]: ball, own 5, opponent 5
  function toWorld(obs) {
    const w = new Float64Array(22);
    w[0] = obs[20] * SX; w[1] = obs[21] * SY;
    for (let k = 0; k < 10; k++) { w[2 + 2 * k] = obs[2 * k] * SX; w[3 + 2 * k] = obs[2 * k + 1] * SY; }
    return w;
  }

  function candidates(net, obs, world, topK) {
    const out = [], seen = new Set();
    const add = (p, power, ang) => {
      const key = `${p},${power},${ang}`;
      if (!seen.has(key)) { seen.add(key); out.push([p, power, ang]); }
    };
    const bx = world[0], by = world[1];
    for (const [tx, ty] of [[HALF_W + 0.3, 0], [HALF_W, 0.55], [HALF_W, -0.55]]) {
      let ux = tx - bx, uy = ty - by;
      const n = Math.sqrt(ux * ux + uy * uy);
      ux /= n; uy /= n;
      const cx = bx - ux * CONTACT, cy = by - uy * CONTACT;
      for (let p = 0; p < 5; p++) {
        const ang = mod360(Math.atan2(cy - world[3 + 2 * p], cx - world[2 + 2 * p]) * DEG);
        for (const power of [1.0, 0.8, 0.6, 0.45, 0.3]) add(p, power, ang);
      }
    }
    const lp = logits(net, obs).map((z) => {
      const m = Math.max(...z);
      let s = 0;
      for (const v of z) s += Math.exp(v - m);
      const lse = m + Math.log(s);
      return Array.from(z, (v) => v - lse);
    });
    const [nP, nPow, nAng] = net.dims;
    const joint = new Float64Array(nP * nPow * nAng);
    for (let p = 0, k = 0; p < nP; p++)
      for (let i = 0; i < nPow; i++)
        for (let j = 0; j < nAng; j++) joint[k++] = lp[0][p] + lp[1][i] + lp[2][j];
    const idx = Array.from(joint.keys()).sort((a, b) => joint[b] - joint[a]).slice(0, topK);
    for (const k of idx) {
      const p = Math.floor(k / (nPow * nAng)), i = Math.floor(k / nAng) % nPow, j = k % nAng;
      add(p, (i + 1) * 0.05, j * 3);
    }
    return out;
  }

  // sim(world, kickoff, disk 0..4, power, angle) plays a kick for the team in
  // Red's slots and returns { foul } | { goal: 0|1 } | { goal: null, obs, missed }
  // with obs the opponent's view afterwards (given by game.js).
  // Past `deadline` (performance.now() ms; slow devices) step 3 stops and the
  // best kick checked so far is played.
  function* search(net, obs, sim, foulValue, deadline = Infinity) {
    let sims = 0;
    function* outcome(world, kickoff, c) {
      const r = sim(world, kickoff, c[0], c[1], c[2]);
      sims++;
      yield;
      if (r.foul) return [foulValue, null, false];
      if (r.goal !== null) return [r.goal === 0 ? 1 : -1, null, false];
      return [-vTrue(net, r.obs) - P.miss * (r.missed ? 1 : 0), r.obs, r.missed];
    }
    const byScore = (res) => Array.from(res.keys()).sort((a, b) => res[b][0] - res[a][0]);
    const refinements = ([p, power, ang]) =>
      [-1.5, -0.75, 0.75, 1.5].map((da) => [p, power, mod360(ang + da)])
        .concat([-0.025, 0.025].map((dp) => [p, Math.min(1, Math.max(0.02, power + dp)), ang]));
    // the opponent's best reply, searched like a move of its own; stops at `bound`
    function* bestReply(o, bound) {
      const world = toWorld(o), kickoff = o[22] > 0.5;
      const cands = candidates(net, o, world, P.topK), res = [];
      for (const c of cands) {
        const s = (yield* outcome(world, kickoff, c))[0];
        res.push([s]);
        if (s >= bound) return s;
      }
      let best = Math.max(...res.map((r) => r[0]));
      for (const k of byScore(res).slice(0, P.refine)) {
        for (const c of refinements(cands[k])) {
          best = Math.max(best, (yield* outcome(world, kickoff, c))[0]);
          if (best >= bound) return best;
        }
      }
      return best;
    }

    const world = toWorld(obs), kickoff = obs[22] > 0.5;
    if (kickoff) return { kick: KICKOFF.slice(), sims, goal: false };
    const cands = candidates(net, obs, world, P.topK);
    const res = [];
    for (const c of cands) res.push(yield* outcome(world, kickoff, c));
    for (const k of byScore(res).slice(0, P.refine)) {         // finer angles / powers
      for (const c of refinements(cands[k])) { cands.push(c); res.push(yield* outcome(world, kickoff, c)); }
    }
    const top = argmax(res.map((r) => r[0]));
    if (res[top][0] >= 1) {                                    // a goal: a robust one
      for (const k of byScore(res)) {
        if (res[k][0] < 1) break;
        const [p, power, ang] = cands[k];
        let robust = true;
        for (const d of [-0.1, 0.1]) {
          if ((yield* outcome(world, kickoff, [p, power, mod360(ang + d)]))[0] < 1) { robust = false; break; }
        }
        if (robust) return { kick: cands[k], sims, goal: true };
      }
      return { kick: cands[top], sims, goal: true };
    }
    let bestVal = -Infinity, best = cands[top];
    for (const k of byScore(res).slice(0, P.width)) {
      if (bestVal > -Infinity && performance.now() > deadline) break;
      const [s, o, missed] = res[k];
      const val = o === null ? s : -(yield* bestReply(o, -bestVal)) - P.miss * (missed ? 1 : 0);
      if (val > bestVal) { bestVal = val; best = cands[k]; }
    }
    return { kick: best, sims, goal: false };
  }

  return { load, logits, act, vTrue, search, loadManifest };
})();
