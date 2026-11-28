"""Checks for the RL game layer. Run: python test_football.py (or pytest)."""
import numpy as np

from agents import HeuristicAgent, RandomAgent
from arena import point_win_rate
from football import (A_FRIC, BALL_R, HALF_W, N_DISKS, Match, find_goal, home_positions)


def ball_x_dense(rec, samples=200):
    """Ball x sampled densely along the exact trajectory (independent of find_goal)."""
    xs = [rec[:, 1]]
    for k in range(len(rec)):
        t, x, _, vx, vy = rec[k, :5]
        v = np.hypot(vx, vy)
        if v == 0:
            continue
        span = min(rec[k + 1, 0] - t if k + 1 < len(rec) else np.inf, v / A_FRIC)
        tau = np.linspace(0, span, samples)
        xs.append(x + (v * tau - 0.5 * A_FRIC * tau ** 2) * vx / v)
    return np.concatenate(xs)


def test_goal_detection_matches_dense_sampling():
    rng = np.random.default_rng(0)
    m = Match()
    line = HALF_W + BALL_R
    goals = 0
    for _ in range(5000):
        m.reset(int(rng.integers(2)))
        m.kickoff_pending = False
        p = home_positions()
        p[0] = [rng.uniform(1.5, 4.5) * rng.choice([-1, 1]), rng.uniform(-1.5, 1.5)]
        m.table.set_positions(p)
        rec = m.table.shoot(int(rng.integers(1, N_DISKS)), rng.uniform(0.2, 1), rng.uniform(0, 360))
        g = find_goal(rec)
        x = ball_x_dense(rec)
        crossed = np.abs(x) >= line - 1e-9
        assert (g is not None) == crossed.any()
        if g is not None:
            goals += 1
            assert g[1] == (0 if x[np.argmax(crossed)] > 0 else 1)
    assert goals > 20, goals


def test_mirror_symmetry():
    """Blue's canonical action from the mirrored state reproduces Red's shot, mirrored."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        a = np.array([rng.integers(5), rng.integers(20), rng.integers(120)])
        m0, m1 = Match(), Match()
        m0.reset(0); m1.reset(1)
        m0.kickoff_pending = m1.kickoff_pending = False
        assert np.allclose(m0.observe(0), m1.observe(1))
        m0.kick_action(a); m1.kick_action(a)
        p0, p1 = m0.positions(), m1.positions()
        mirrored = p1 * [-1, 1]
        mirrored[1:6], mirrored[6:11] = mirrored[6:11].copy(), mirrored[1:6].copy()
        assert np.allclose(p0, mirrored, atol=1e-7), np.abs(p0 - mirrored).max()


def test_kickoff_goal_is_a_foul():
    m = Match()
    for p in (3, 4):
        for a in np.arange(-45, 45, 0.5):
            for pw in (0.6, 0.8, 1.0):
                m.reset(0)
                res = m.kick(p, pw, a)
                if res.foul:
                    assert m.score == [0, 0] and m.turn == 1 and m.kickoff_pending
                    assert np.allclose(m.positions(), home_positions())
                    return
    raise AssertionError("no direct kick-off goal found to test the foul rule")


def test_heuristic_beats_random():
    r = point_win_rate(HeuristicAgent(), RandomAgent(seed=0), n_points=60)
    assert r["win"] > 0.6, r


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
