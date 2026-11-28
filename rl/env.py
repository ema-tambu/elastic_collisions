"""Gymnasium environment for self-play.

The learner is one team; the other team is played inside the environment by an
opponent drawn from a pool (random / heuristic / frozen snapshots of the
learner). From the learner's point of view one step = its kick + the
opponent's reply, so the opponent is just part of the dynamics.

Episode = one point: it ends at the first goal (either side), or is truncated
after `max_kicks` learner kicks. Kick-off team is random.

Reward (per learner step):
    +1 if the learner's team scores, -1 if the opponent scores (own goals count
    for the other team), -kick_cost per kick, plus potential-based shaping
    F = gamma * Phi(s') - Phi(s), Phi(s) = -shaping * (ball distance to the
    opponent's goal) / field length, Phi(terminal) = 0. Potential-based shaping
    rewards moving the ball towards the goal without changing which policy is
    optimal (Ng et al., 1999): it can't be farmed by parking the ball.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from agents import HeuristicAgent, PolicyAgent, RandomAgent
from football import ACTION_DIMS, HALF_W, OBS_DIM, SIDE, Match

FIELD_LEN = 2 * HALF_W


class OpponentPool:
    """Opponents sampled per episode: the latest snapshot most of the time,
    older snapshots to avoid forgetting, and the baselines occasionally."""

    def __init__(self, rng, p_latest=0.5, p_baseline=0.1, max_snapshots=20):
        self.rng = rng
        self.baselines = [RandomAgent(seed=int(rng.integers(1 << 31))), HeuristicAgent()]
        self.snapshots: list[PolicyAgent] = []
        self.p_latest, self.p_baseline, self.max_snapshots = p_latest, p_baseline, max_snapshots

    def reseed(self, rng):
        self.rng = rng
        self.baselines[0].rng = np.random.default_rng(int(rng.integers(1 << 31)))

    def add(self, path: str):
        self.snapshots.append(PolicyAgent(path, deterministic=False, name=path))
        self.snapshots = self.snapshots[-self.max_snapshots:]

    def sample(self):
        if not self.snapshots:
            return self.baselines[int(self.rng.random() < 0.3)]      # start: mostly random
        u = self.rng.random()
        if u < self.p_baseline:
            return self.baselines[int(self.rng.integers(2))]
        if u < self.p_baseline + self.p_latest or len(self.snapshots) == 1:
            return self.snapshots[-1]
        return self.snapshots[int(self.rng.integers(len(self.snapshots) - 1))]


class SelfPlayEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, max_kicks=60, kick_cost=0.01, shaping=0.1, gamma=0.99, seed=None):
        super().__init__()
        self.action_space = spaces.MultiDiscrete(ACTION_DIMS)
        self.observation_space = spaces.Box(-2.0, 2.0, shape=(OBS_DIM,), dtype=np.float32)
        self.max_kicks, self.kick_cost, self.shaping, self.gamma = max_kicks, kick_cost, shaping, gamma
        self.rng = np.random.default_rng(seed)
        self.pool = OpponentPool(self.rng)
        self.match = Match()

    # called from the training process through VecEnv.env_method
    def add_opponent(self, path: str):
        self.pool.add(path)

    def _potential(self) -> float:
        ball = self.match.positions()[0]
        goal = np.array([SIDE[self.me] * HALF_W, 0.0])        # opponent's goal mouth
        return -self.shaping * np.linalg.norm(ball - goal) / FIELD_LEN

    def _opponent_moves(self) -> int | None:
        """Let the opponent kick until it is the learner's turn. Returns the
        scoring team if a goal happens."""
        while self.match.turn != self.me:
            res = self.match.kick_action(self.opponent.act(self.match.observe(1 - self.me)))
            if res.goal_team is not None:
                return res.goal_team
        return None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.pool.reseed(self.rng)
        self.me = int(self.rng.integers(2))
        self.opponent = self.pool.sample()
        self.match.reset(kickoff_team=int(self.rng.integers(2)))
        self.kicks = 0
        self._opponent_moves()               # a kick-off can't score: always None here
        return self.match.observe(self.me), {}

    def step(self, action):
        phi = self._potential()
        self.kicks += 1
        res = self.match.kick_action(action)
        goal = res.goal_team if res.goal_team is not None else self._opponent_moves()

        reward = -self.kick_cost
        info = {"foul": res.foul, "events": res.n_events}
        if goal is not None:
            won = goal == self.me
            reward += (1.0 if won else -1.0) - phi            # Phi(terminal) = 0
            info["point_won"] = won
            return self.match.observe(self.me), reward, True, False, info
        reward += self.gamma * self._potential() - phi
        truncated = self.kicks >= self.max_kicks
        return self.match.observe(self.me), reward, False, truncated, info
