"""Agents: map a canonical observation to a discrete action (player, power idx, angle idx)."""
from __future__ import annotations

import numpy as np

from football import (A_FRIC, ACTION_DIMS, ANGLES, BALL_R, GOAL_DEPTH, HALF_H, HALF_W,
                      MAX_V, N_DISKS, PLAYER_R, POWERS)


class RandomAgent:
    name = "random"

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        return np.array([self.rng.integers(n) for n in ACTION_DIMS])


class HeuristicAgent:
    """Scripted baseline: pick the own disk best placed behind the ball and
    shoot it through the ball towards the centre of the opponent's goal.
    Aim noise keeps it from being exploitable by one memorised sequence (and
    makes evaluation points independent)."""
    name = "heuristic"

    def __init__(self, hit_speed=4.0, angle_noise=4.0, power_noise=0.05, seed=None):
        self.hit_speed, self.angle_noise, self.power_noise = hit_speed, angle_noise, power_noise
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        p = obs[:-1].reshape(N_DISKS, 2) * [HALF_W + GOAL_DEPTH, HALF_H]
        own, ball = p[:5], p[10]
        kickoff = obs[-1] > 0.5

        to_goal = np.array([HALF_W + 0.3, 0.0]) - ball
        u = to_goal / np.linalg.norm(to_goal)
        contact = ball - u * (BALL_R + PLAYER_R)          # shooter centre at impact

        d = contact - own
        dist = np.linalg.norm(d, axis=1) + 1e-9
        behind = (d @ u) / dist                            # 1 = straight behind the ball
        score = dist - 2.0 * np.clip(behind, 0, None)      # prefer close and well aligned
        player = int(np.argmin(score))

        direction = d[player] / dist[player]
        angle = (np.degrees(np.arctan2(direction[1], direction[0]))
                 + self.rng.normal(0, self.angle_noise)) % 360
        hit = 2.0 if kickoff else self.hit_speed           # gentle kick-off: a direct goal is a foul
        v0 = np.sqrt(hit ** 2 + 2 * A_FRIC * dist[player])
        power = np.clip(v0 / MAX_V + self.rng.normal(0, self.power_noise), POWERS[0], 1.0)
        return np.array([player,
                         int(np.argmin(np.abs(POWERS - power))),
                         int(np.argmin(np.abs((ANGLES - angle + 180) % 360 - 180)))])


class NumpyPolicy:
    """The actor of a saved SB3 MlpPolicy, evaluated with numpy.

    SB3's MlpPolicy is obs -> [Linear, tanh] x 2 -> action logits, split per
    action head (player, power, angle). Loading only the weights takes
    milliseconds (PPO.load rebuilds the whole algorithm), and a numpy forward
    for one observation is ~10x faster than going through torch.
    """

    def __init__(self, path: str):
        import io
        import zipfile

        import torch
        with zipfile.ZipFile(path) as z:
            sd = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)
        w = {k: v.numpy().astype(np.float64) for k, v in sd.items()}
        self.layers = []
        i = 0
        while f"mlp_extractor.policy_net.{i}.weight" in w:
            self.layers.append((w[f"mlp_extractor.policy_net.{i}.weight"].T.copy(),
                                w[f"mlp_extractor.policy_net.{i}.bias"]))
            i += 2                                   # Linear, Tanh, Linear, Tanh
        self.head = (w["action_net.weight"].T.copy(), w["action_net.bias"])
        self.splits = np.cumsum(ACTION_DIMS)[:-1]

    def logits(self, obs):
        h = np.asarray(obs, dtype=np.float64)
        for W, b in self.layers:
            h = np.tanh(h @ W + b)
        return np.split(h @ self.head[0] + self.head[1], self.splits, axis=-1)

    def act(self, obs, rng=None):
        """Argmax per head, or a sample from each categorical if `rng` is given."""
        out = []
        for z in self.logits(obs):
            if rng is None:
                out.append(int(np.argmax(z)))
            else:
                c = np.cumsum(np.exp(z - z.max()))
                out.append(min(int(np.searchsorted(c, rng.random() * c[-1], side="right")), len(c) - 1))
        return np.array(out)


_POLICY_CACHE: dict = {}   # path -> NumpyPolicy, shared by all environments of a process


def load_policy(path: str) -> NumpyPolicy:
    if path not in _POLICY_CACHE:
        _POLICY_CACHE[path] = NumpyPolicy(path)
    return _POLICY_CACHE[path]


def prune_policy_cache(keep):
    """Drop cached policies whose path is not in `keep` (league members left the pool)."""
    for path in list(_POLICY_CACHE):
        if path not in keep:
            del _POLICY_CACHE[path]


class PolicyAgent:
    """A trained policy: a path to a saved model (numpy forward), a
    NumpyPolicy, or a live SB3 policy (the learner itself, during evaluation)."""

    def __init__(self, policy, deterministic=False, name="policy", seed=None):
        if isinstance(policy, str):
            policy = load_policy(policy)
        self.policy = policy
        self.deterministic = deterministic
        self.name = name
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        if isinstance(self.policy, NumpyPolicy):
            return self.policy.act(obs, None if self.deterministic else self.rng)
        action, _ = self.policy.predict(obs, deterministic=self.deterministic)
        return action
