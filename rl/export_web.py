"""Export trained networks for the web game's "vs AI" mode.

Each level becomes one little-endian float32 file holding the actor MLP
(obs -> tanh 256 -> tanh 256 -> action logits) as W1 b1 W2 b2 W3 b3, then the
critic (obs -> tanh 256 -> tanh 256 -> value) the same way; every W stored
[in][out] row-major. web/ai/models.json lists the levels and the shapes.
The browser's lookahead search (web/ai.js, as rl/search.py) uses both.

    python export_web.py --out ../web/ai best=runs/league-v3/C/best_frozen.zip
"""
from __future__ import annotations

import argparse
import json
import os
import zipfile

import numpy as np

from agents import NumpyPolicy
from search import NumpyValue
from football import ACTION_DIMS, OBS_DIM


def steps_of(path: str) -> int:
    with zipfile.ZipFile(path) as z:
        return int(json.loads(z.read("data"))["num_timesteps"])


def export(path: str, out: str) -> tuple[list, list]:
    pol, val = NumpyPolicy(path), NumpyValue(path)
    parts, shapes = [], ([], [])
    for net, shape in ((pol, shapes[0]), (val, shapes[1])):
        for W, b in net.layers + [net.head]:
            parts += [W.ravel(), b]
            shape.append(list(W.shape))
    np.concatenate(parts).astype("<f4").tofile(out)
    return shapes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../web/ai")
    ap.add_argument("levels", nargs="+", help="level=snapshot.zip (the web game loads \"best\")")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    manifest = {"obs_dim": OBS_DIM, "action_dims": list(ACTION_DIMS), "levels": {}}
    for item in args.levels:
        level, path = item.split("=", 1)
        manifest["shape"], manifest["value_shape"] = export(path, os.path.join(args.out, f"{level}.bin"))
        manifest["levels"][level] = {"file": f"{level}.bin", "steps": steps_of(path)}
        print(f"{level}: {path} ({steps_of(path):,} steps) -> {level}.bin")
    with open(os.path.join(args.out, "models.json"), "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
