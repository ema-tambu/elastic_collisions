// Trained opponent for the "vs AI" mode.
//
// The policy is the actor network trained by self-play PPO (see rl/ in the
// repository): 23 inputs -> tanh 256 -> tanh 256 -> 145 logits, split into
// three choices: which disk (5), power (20 steps of 5 %), angle (120 steps of
// 3 degrees). The bot plays the most likely move. Weights come from
// rl/export_web.py: float32, W1 b1 W2 b2 W3 b3, each W stored [in][out].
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
    const layers = [];
    let o = 0;
    for (const [nIn, nOut] of m.shape) {
      const W = w.subarray(o, o += nIn * nOut);
      const b = w.subarray(o, o += nOut);
      layers.push({ nIn, nOut, W, b });
    }
    if (o !== w.length) throw new Error(`ai/${m.levels[level].file}: unexpected size`);
    return { layers, dims: m.action_dims };
  }

  function load(level) {
    if (!cache[level]) cache[level] = fetchNet(level).catch((e) => { delete cache[level]; throw e; });
    return cache[level];
  }

  // Forward pass in double precision (like the numpy reference); returns the
  // logits of the three action heads.
  function logits(net, obs) {
    let h = Float64Array.from(obs);
    net.layers.forEach(({ nIn, nOut, W, b }, k) => {
      const out = Float64Array.from(b);
      for (let i = 0; i < nIn; i++) {
        const x = h[i], row = i * nOut;
        if (x !== 0) for (let j = 0; j < nOut; j++) out[j] += x * W[row + j];
      }
      if (k < net.layers.length - 1) for (let j = 0; j < nOut; j++) out[j] = Math.tanh(out[j]);
      h = out;
    });
    const heads = [];
    let o = 0;
    for (const n of net.dims) { heads.push(h.subarray(o, o + n)); o += n; }
    return heads;
  }

  const argmax = (z) => z.reduce((best, v, i) => (v > z[best] ? i : best), 0);

  // obs: Float32Array(23) in the canonical frame -> [disk 0..4, power idx, angle idx]
  function act(net, obs) { return logits(net, obs).map(argmax); }

  return { load, logits, act, loadManifest };
})();
