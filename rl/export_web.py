"""Export trained actors for the web game's "vs AI" mode.

Each level becomes one little-endian float32 file holding the actor MLP
(obs -> tanh 256 -> tanh 256 -> action logits) as W1 b1 W2 b2 W3 b3, every W
stored [in][out] row-major. web/ai/models.json lists the levels and the shape.

    python export_web.py --out ../web/ai easy=runs/.../snap_4M.zip \
        medium=runs/.../snap_12M.zip hard=runs/.../best_vs_heuristic.zip
"""
from __future__ import annotations

import argparse
import json
import os
import zipfile

import numpy as np

from agents import NumpyPolicy
from football import ACTION_DIMS, OBS_DIM


def steps_of(path: str) -> int:
    with zipfile.ZipFile(path) as z:
        return int(json.loads(z.read("data"))["num_timesteps"])


def export(path: str, out: str) -> list[list[int]]:
    pol = NumpyPolicy(path)
    parts, shape = [], []
    for W, b in pol.layers + [pol.head]:
        parts += [W.ravel(), b]
        shape.append(list(W.shape))
    np.concatenate(parts).astype("<f4").tofile(out)
    return shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../web/ai")
    ap.add_argument("levels", nargs="+", help="level=snapshot.zip, easiest first")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    manifest = {"obs_dim": OBS_DIM, "action_dims": list(ACTION_DIMS), "levels": {}}
    for item in args.levels:
        level, path = item.split("=", 1)
        shape = export(path, os.path.join(args.out, f"{level}.bin"))
        manifest["shape"] = shape
        manifest["levels"][level] = {"file": f"{level}.bin", "steps": steps_of(path)}
        print(f"{level}: {path} ({steps_of(path):,} steps) -> {level}.bin")
    with open(os.path.join(args.out, "models.json"), "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
