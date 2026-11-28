"""Disk football rules on top of the exact C++ engine (mirrors web/game.js).

World frame: Red (team 0) defends the left goal and attacks +x, Blue (team 1)
the opposite. Disk 0 is the ball, 1..5 Red, 6..10 Blue.

Agents never see the world frame: `observe(team)` and `world_angle(team, ...)`
convert to a *canonical* frame in which the acting team always attacks +x
(Blue's view is mirrored in x), so one network can play both sides.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from elastic_engine import Table

# --- fixed parameters (the web game's defaults) ------------------------------
HALF_W, HALF_H = 5.0, 3.0           # field 10 x 6 m
GOAL_HALF, GOAL_DEPTH, POST_R = 0.75, 0.5, 0.06
BALL_R, BALL_M = 0.15, 1.2
PLAYER_R, PLAYER_M = 0.25, 2.0
MU, G, MAX_V = 0.15, 9.80665, 9.0
A_FRIC = MU * G
GOALS_TO_WIN = 3

FORMATION = np.array([[-4.4, 0.0], [-3.0, 1.3], [-3.0, -1.3], [-1.5, 0.7], [-1.5, -0.7]])
N_PLAYERS = 5
N_DISKS = 1 + 2 * N_PLAYERS
SIDE = (1.0, -1.0)                  # attacking direction of team 0 / team 1

# --- discrete action grid ----------------------------------------------------
POWERS = np.arange(1, 21) * 0.05    # 5 %, 10 %, ..., 100 %
ANGLES = np.arange(120) * 3.0       # 0, 3, ..., 357 degrees (canonical frame)
ACTION_DIMS = (N_PLAYERS, len(POWERS), len(ANGLES))
OBS_DIM = 2 * N_DISKS + 1


def home_positions() -> np.ndarray:
    pos = np.zeros((N_DISKS, 2))
    pos[1:6] = FORMATION
    pos[6:11] = FORMATION * [-1.0, 1.0]
    return pos


def make_table() -> Table:
    t = Table(2 * HALF_W, 2 * HALF_H, MAX_V, MU, G)
    t.clear_walls()
    X, Y, Gh, D = HALF_W, HALF_H, GOAL_HALF, GOAL_DEPTH
    t.add_wall(-X, Y, X, Y)
    t.add_wall(-X, -Y, X, -Y)
    for s in (-1.0, 1.0):
        t.add_wall(s * X, Gh, s * X, Y)
        t.add_wall(s * X, -Y, s * X, -Gh)
        t.add_wall(s * X, Gh, s * (X + D), Gh)
        t.add_wall(s * (X + D), Gh, s * (X + D), -Gh)
        t.add_wall(s * (X + D), -Gh, s * X, -Gh)
        t.add_post(s * X, Gh, POST_R)
        t.add_post(s * X, -Gh, POST_R)
    for i, (x, y) in enumerate(home_positions()):
        t.add_disk(x, y, BALL_R if i == 0 else PLAYER_R, BALL_M if i == 0 else PLAYER_M)
    return t


def find_goal(rec: np.ndarray) -> tuple[float, int] | None:
    """First instant the ball is wholly over a goal line, from a shot record.

    Between events the ball moves on a straight line with constant
    deceleration, so the crossing is found exactly per segment.
    Returns (time since the kick, scoring team) or None.
    """
    line = HALF_W + BALL_R
    t0 = rec[0, 0]
    n = len(rec)
    for k in range(n):
        t, x, _, vx, vy = rec[k, :5]
        if abs(x) >= line:
            return t - t0, 0 if x > 0 else 1
        v = np.hypot(vx, vy)
        if v == 0.0 or vx == 0.0:
            continue
        ux = vx / v
        span = min(rec[k + 1, 0] - t if k + 1 < n else np.inf, v / A_FRIC)
        x_end = x + (v * span - 0.5 * A_FRIC * span * span) * ux
        if abs(x_end) >= line:
            d_need = (np.sign(x_end) * line - x) / ux
            disc = max(0.0, v * v - 2 * A_FRIC * d_need)
            return t - t0 + d_need / ((v + np.sqrt(disc)) / 2), 0 if x_end > 0 else 1
    return None


@dataclass
class KickResult:
    goal_team: int | None   # team credited with a goal (own goals count for the other team)
    foul: bool              # ball went in straight from a kick-off: no goal
    n_events: int
    record: np.ndarray      # engine output, (n_events, 1 + 4 N), world frame


class Match:
    """One match: turns, kick-off rule, goals, score."""

    def __init__(self):
        self.table = make_table()
        self.reset()

    def reset(self, kickoff_team: int = 0):
        self.score = [0, 0]
        self.over = False
        self._kickoff(kickoff_team)

    def _kickoff(self, team: int):
        self.table.set_positions(home_positions())
        self.turn = team
        self.kickoff_pending = True

    def positions(self) -> np.ndarray:
        return self.table.positions()

    def kick(self, player: int, power: float, angle_deg: float) -> KickResult:
        """The team to play kicks its `player` (0..4) in world angle `angle_deg`."""
        assert not self.over, "match is over"
        shooter = self.turn
        rec = self.table.shoot(1 + N_PLAYERS * shooter + player, power, angle_deg)
        goal = find_goal(rec)
        was_kickoff, self.kickoff_pending = self.kickoff_pending, False
        if goal is not None and was_kickoff:
            self._kickoff(1 - shooter)                     # foul: opponents kick off
            return KickResult(None, True, len(rec) - 1, rec)
        if goal is not None:
            team = goal[1]
            self.score[team] += 1
            self.over = self.score[team] >= GOALS_TO_WIN
            self._kickoff(1 - team)                        # conceding team kicks off
            return KickResult(team, False, len(rec) - 1, rec)
        self.turn = 1 - shooter
        return KickResult(None, False, len(rec) - 1, rec)

    # --- canonical frame --------------------------------------------------------
    def observe(self, team: int) -> np.ndarray:
        """[own 5 (x, y), opponents 5 (x, y), ball (x, y), kickoff flag], normalised."""
        p = self.positions().copy()
        p[:, 0] *= SIDE[team]
        own = p[1 + N_PLAYERS * team: 1 + N_PLAYERS * (team + 1)]
        opp = p[1 + N_PLAYERS * (1 - team): 1 + N_PLAYERS * (2 - team)]
        xy = np.concatenate([own, opp, p[:1]]) / [HALF_W + GOAL_DEPTH, HALF_H]
        return np.append(xy.ravel(), float(self.kickoff_pending)).astype(np.float32)

    @staticmethod
    def world_angle(team: int, canonical_deg: float) -> float:
        return canonical_deg if team == 0 else (180.0 - canonical_deg) % 360.0

    def kick_action(self, action) -> KickResult:
        """Kick with a discrete action (player, power index, angle index) in the
        canonical frame of the team to play."""
        player, p_idx, a_idx = (int(a) for a in action)
        return self.kick(player, float(POWERS[p_idx]), self.world_angle(self.turn, ANGLES[a_idx]))
