"""One-move lookahead with the exact engine.

The policy network alone picks a kick from one look at the pitch: it has to
have memorised, in its weights, where each kick sends the ball. Here the
engine plays the candidate kicks instead and the agent keeps the best outcome:

    candidates  the policy's most likely kicks (joint over disk, power, angle)
                + geometric shots: each own disk through the ball towards the
                goal (centre and both corners) at several powers
    outcome     goal: +1, own goal: -1, foul (straight in from the kick-off):
                the opponent's kick-off; otherwise the position after the kick
                scored by the value network from the opponent's side, negated
    refinement  the best few are re-tried with finer angle / power steps
                (continuous, off the 3 deg / 5 % grid of the policy)

A kick that doesn't touch the ball costs `miss_penalty`: positional kicks are
allowed, but only when the value network clearly prefers them.

Goals: the first scoring kick that still scores with the angle moved by
+-0.1 degrees (the search starts from positions rounded to float32, so a shot
that only just grazes in might miss on the real pitch).

Kick-off: the position is always the same, so the kick is precomputed
(KICKOFF): of all 12,000 grid kick-offs, one that touches the ball and after
which even a much deeper search (1,500 policy kicks, 30 refined, 80 checked
two moves deep) finds no goal for the opponent. Without it, every kick-off
the search considers leaves an open shot, and the team kicking off loses.

Everything runs in the canonical frame (the acting team attacks +x, Red's
slots), so one scratch Match serves both sides.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np

from agents import NumpyPolicy
from football import (ACTION_DIMS, ANGLES, BALL_R, GOAL_DEPTH, GOAL_HALF, HALF_H, HALF_W,
                      N_DISKS, PLAYER_R, POWERS, Match, home_positions)

SCALE = np.array([HALF_W + GOAL_DEPTH, HALF_H])
SHAPING, FIELD_LEN = 0.1, 2 * HALF_W          # as in env.py: V_true = V_shaped + Phi
KICKOFF = (4, 1.0, 3.0)                       # disk, power, canonical angle (see above)


class NumpyValue:
    """The critic of a saved SB3 MlpPolicy: obs -> tanh 256 -> tanh 256 -> V."""

    def __init__(self, path: str):
        import torch
        with zipfile.ZipFile(path) as z:
            sd = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)
        w = {k: v.numpy().astype(np.float64) for k, v in sd.items()}
        self.layers = []
        i = 0
        while f"mlp_extractor.value_net.{i}.weight" in w:
            self.layers.append((w[f"mlp_extractor.value_net.{i}.weight"].T.copy(),
                                w[f"mlp_extractor.value_net.{i}.bias"]))
            i += 2
        self.head = (w["value_net.weight"].T.copy(), w["value_net.bias"])

    def __call__(self, obs):
        h = np.asarray(obs, dtype=np.float64)
        for W, b in self.layers:
            h = np.tanh(h @ W + b)
        return (h @ self.head[0] + self.head[1])[..., 0]


def obs_to_world(obs) -> tuple[np.ndarray, bool]:
    """Canonical observation -> positions in Red's slots (ball, own 5, opponent 5)."""
    p = np.asarray(obs[:-1], dtype=np.float64).reshape(N_DISKS, 2) * SCALE
    world = np.empty_like(p)
    world[0], world[1:6], world[6:11] = p[10], p[0:5], p[5:10]
    return world, bool(obs[-1] > 0.5)


class SearchAgent:
    """act(obs) -> (player, power, canonical angle in degrees), continuous.

    depth 1: the best candidate by its own outcome (goal, or value afterwards).
    depth 2: if no candidate scores, the `width` best are re-scored by the
    opponent's best reply (the same depth-1 search, refinement included), and
    the agent keeps the kick that leaves the opponent the least: ideally no
    open shot at all. The reply search stops as soon as a reply beats the best
    kick found so far.
    """
    continuous = True

    def __init__(self, path, top_k=160, refine=6, miss_penalty=0.1, geometric=True,
                 depth=2, width=24, book=True, name="search"):
        self.pol, self.val = NumpyPolicy(path), NumpyValue(path)
        self.top_k, self.refine, self.miss_penalty, self.geometric = top_k, refine, miss_penalty, geometric
        self.depth, self.width, self.book = depth, width, book
        self.name = name
        self.m = Match()
        # the opponent's kick-off after a foul, from our side
        self.m.table.set_positions(home_positions())
        self.m.kickoff_pending = True
        self.foul_value = -self._v_true(self.m.observe(1), 1)
        self.sims = 0

    def _v_true(self, obs, team) -> float:
        ball = obs[20:22] * SCALE                       # canonical frame of `team`: it attacks +x
        phi = -SHAPING * np.hypot(ball[0] - HALF_W, ball[1]) / FIELD_LEN
        return float(self.val(obs)) + phi

    def _outcome(self, world, kickoff, player, power, angle):
        """Play one kick on the scratch table: (score, opponent's observation
        afterwards or None if the point ended, whether the ball was missed)."""
        m = self.m
        m.table.set_positions(world)
        m.turn, m.kickoff_pending, m.score, m.over = 0, kickoff, [0, 0], False
        res = m.kick(int(player), float(power), float(angle))
        self.sims += 1
        if res.foul:
            return self.foul_value, None, False
        if res.goal_team is not None:
            return (1.0 if res.goal_team == 0 else -1.0), None, False
        obs = m.observe(1)
        missed = not np.any(res.record[:, 3:5])         # the ball never moved
        return -self._v_true(obs, 1) - self.miss_penalty * missed, obs, missed

    def _candidates(self, obs, world, top_k):
        """Geometric shots first (they score most often), then the policy's top kicks."""
        cands = {}
        if self.geometric:
            ball = world[0]
            for target in ([HALF_W + 0.3, 0.0], [HALF_W, 0.55], [HALF_W, -0.55]):
                u = np.subtract(target, ball)
                u /= np.linalg.norm(u)
                contact = ball - u * (BALL_R + PLAYER_R)
                for p in range(5):
                    d = contact - world[1 + p]
                    ang = float(np.degrees(np.arctan2(d[1], d[0])) % 360)
                    for power in (1.0, 0.8, 0.6, 0.45, 0.3):
                        cands[(p, power, ang)] = None
        logp = [z - np.logaddexp.reduce(z) for z in self.pol.logits(obs)]
        joint = logp[0][:, None, None] + logp[1][None, :, None] + logp[2][None, None, :]
        flat = np.argpartition(joint.ravel(), -top_k)[-top_k:]
        flat = flat[np.argsort(-joint.ravel()[flat], kind="stable")]  # most likely first
        for p, i, j in zip(*np.unravel_index(flat, ACTION_DIMS)):
            cands[(int(p), float(POWERS[i]), float(ANGLES[j]))] = None
        return list(cands)

    @staticmethod
    def _refinements(p, power, ang):
        return [(p, power, (ang + da) % 360) for da in (-1.5, -0.75, 0.75, 1.5)] + \
               [(p, float(np.clip(power + dp, 0.02, 1.0)), ang) for dp in (-0.025, 0.025)]

    def best_reply(self, obs, bound=np.inf) -> float:
        """Depth-1 value of the team to play in `obs` (as act() would search
        it), stopping as soon as it reaches `bound`."""
        world, kickoff = obs_to_world(obs)
        cands = self._candidates(obs, world, self.top_k)
        scores = []
        for c in cands:
            scores.append(self._outcome(world, kickoff, *c)[0])
            if scores[-1] >= bound:
                return scores[-1]
        best = max(scores)
        for k in np.argsort(-np.array(scores), kind="stable")[:self.refine]:
            for c in self._refinements(*cands[k]):
                best = max(best, self._outcome(world, kickoff, *c)[0])
                if best >= bound:
                    return best
        return best

    def act(self, obs):
        world, kickoff = obs_to_world(obs)
        if kickoff and self.book:
            return KICKOFF
        cands = self._candidates(obs, world, self.top_k)
        res = [self._outcome(world, kickoff, *c) for c in cands]
        for k in np.argsort([-r[0] for r in res], kind="stable")[:self.refine]:      # finer angles / powers
            for c in self._refinements(*cands[k]):
                cands.append(c)
                res.append(self._outcome(world, kickoff, *c))
        scores = np.array([r[0] for r in res])
        if scores.max() >= 1.0:                                       # a goal: a robust one
            for k in np.argsort(-scores, kind="stable"):
                if scores[k] < 1.0:
                    break
                p, power, ang = cands[k]
                if all(self._outcome(world, kickoff, p, power, (ang + d) % 360)[0] >= 1.0 for d in (-0.1, 0.1)):
                    return cands[k]
            return cands[int(scores.argmax())]
        if self.depth < 2:
            return cands[int(scores.argmax())]
        best_val, best_c = -np.inf, cands[int(scores.argmax())]
        for k in np.argsort(-scores, kind="stable")[:self.width]:
            s, obs_opp, missed = res[k]
            if obs_opp is None:                                        # foul or own goal
                val = s
            else:
                val = -self.best_reply(obs_opp, bound=-best_val) - self.miss_penalty * missed
            if val > best_val:
                best_val, best_c = val, cands[k]
        return best_c
