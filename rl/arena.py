"""Play agents against each other (evaluation, baselines, replays)."""
from __future__ import annotations

import numpy as np

from football import Match


def kick(m: Match, agent, team: int):
    """`agent` kicks for `team`: a discrete action (policy grid) or, for agents
    with `continuous = True`, (player, power, canonical angle in degrees)."""
    a = agent.act(m.observe(team))
    if getattr(agent, "continuous", False):
        p, power, ang = a
        return m.kick(int(p), float(power), m.world_angle(team, float(ang)))
    return m.kick_action(a)


def play_match(agent0, agent1, kickoff_team=0, max_kicks=400, record=False):
    """Full match to GOALS_TO_WIN. Returns (winner or None if kick limit, score, kicks[, log])."""
    m = Match()
    m.reset(kickoff_team)
    agents = (agent0, agent1)
    log = []
    for kicks in range(1, max_kicks + 1):
        team = m.turn
        res = kick(m, agents[team], team)
        if record:
            log.append({"team": team,
                        "goal": res.goal_team, "foul": res.foul, "record": res.record.tolist()})
        if m.over:
            winner = 0 if m.score[0] > m.score[1] else 1
            return (winner, list(m.score), kicks, log) if record else (winner, list(m.score), kicks)
    return (None, list(m.score), max_kicks, log) if record else (None, list(m.score), max_kicks)


def point_win_rate(agent, opponent, n_points=100, max_kicks=60, seed=0):
    """Fraction of points won by `agent` (sides and kick-off alternate).
    A point ends at the first goal; points hitting the kick limit count as draws."""
    rng = np.random.default_rng(seed)
    wins = draws = kicks_total = 0
    m = Match()
    for i in range(n_points):
        side = i % 2
        m.reset(kickoff_team=int(rng.integers(2)))
        agents = {side: agent, 1 - side: opponent}
        for k in range(max_kicks):
            team = m.turn
            res = kick(m, agents[team], team)
            if res.goal_team is not None:
                wins += res.goal_team == side
                break
        else:
            draws += 1
        kicks_total += k + 1
    return {"win": wins / n_points, "draw": draws / n_points,
            "loss": 1 - (wins + draws) / n_points, "kicks_per_point": kicks_total / n_points}
