"""Gymnasium environment for self-play.

The learner is one team; the other team is played inside the environment by an
opponent drawn from a pool (random / heuristic / frozen snapshots of the
learner). From the learner's point of view one step = its kick + the
opponent's reply, so the opponent is just part of the dynamics.

Episode = one point: it ends at the first goal (either side), or as a draw
after `max_kicks` learner kicks (penalised by `draw_penalty`, so stalling is
never safe). Kick-off team is random.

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

from agents import HeuristicAgent, PolicyAgent, RandomAgent, prune_policy_cache
from football import ACTION_DIMS, HALF_W, OBS_DIM, SIDE, Match

FIELD_LEN = 2 * HALF_W


class OpponentPool:
    """Opponents sampled per episode from a categorical distribution over
    named members: "random", "heuristic" or a snapshot path. The training
    process (league) decides the probabilities and broadcasts them with
    `set_opponents`; agents are built lazily and cached per process."""

    def __init__(self, rng):
        self.rng = rng
        self.random = RandomAgent(seed=int(rng.integers(1 << 31)))
        self.agents = {"random": self.random, "heuristic": HeuristicAgent()}
        self.names, self.probs = ["random", "heuristic"], np.array([0.7, 0.3])

    def reseed(self, rng):
        self.rng = rng
        self.random.rng = np.random.default_rng(int(rng.integers(1 << 31)))

    def set(self, names, probs):
        probs = np.asarray(probs, dtype=float)
        self.names, self.probs = list(names), probs / probs.sum()
        keep = set(self.names) | {"random", "heuristic"}
        self.agents = {k: v for k, v in self.agents.items() if k in keep}
        prune_policy_cache(keep)

    def sample(self):
        name = self.names[int(self.rng.choice(len(self.names), p=self.probs))]
        if name not in self.agents:
            self.agents[name] = PolicyAgent(name, deterministic=False, name=name)
        return name, self.agents[name]


class SelfPlayEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, max_kicks=60, kick_cost=0.01, shaping=0.1, gamma=0.99,
                 draw_penalty=0.3, seed=None):
        super().__init__()
        self.action_space = spaces.MultiDiscrete(ACTION_DIMS)
        self.observation_space = spaces.Box(-2.0, 2.0, shape=(OBS_DIM,), dtype=np.float32)
        self.max_kicks, self.kick_cost, self.shaping, self.gamma = max_kicks, kick_cost, shaping, gamma
        self.draw_penalty = draw_penalty
        self.rng = np.random.default_rng(seed)
        self.pool = OpponentPool(self.rng)
        self.match = Match()

    # called from the training process through VecEnv.env_method
    def set_opponents(self, names, probs):
        self.pool.set(names, probs)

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
        self.opp_name, self.opponent = self.pool.sample()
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
        if goal is not None:                                  # Phi(terminal) = 0
            won = goal == self.me
            reward += (1.0 if won else -1.0) - phi
            info.update(point_won=won, outcome=float(won), opponent=self.opp_name)
            return self.match.observe(self.me), reward, True, False, info
        if self.kicks >= self.max_kicks:                      # draw: a real (penalised) end
            reward += -self.draw_penalty - phi
            info.update(outcome=0.5, opponent=self.opp_name)
            return self.match.observe(self.me), reward, True, False, info
        reward += self.gamma * self._potential() - phi
        return self.match.observe(self.me), reward, False, False, info
