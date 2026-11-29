# Self-play RL for disk football

PPO agents learn the web game in a small league: independent learners play each other, their own past versions and a scripted baseline.
Physics is the same exact C++ engine, called through pybind11.

| file | what |
|---|---|
| `football.py` | rules (turns, goals, kick-off foul) and the canonical frame: every team "attacks +x" |
| `env.py` | Gymnasium env: one step = my kick + the opponent's reply; episode = one point |
| `agents.py` | random, scripted heuristic, and trained-policy agents |
| `arena.py` | matches / win rates between agents |
| `train.py` | one league learner: PPO (SB3), snapshots, opponent sampling, evaluation |
| `vec_env.py` | multiprocess VecEnv with several environments per process |
| `run_long.sh` | starts a learner in the background |
| `search.py` | lookahead with the exact engine: tries candidate kicks, keeps the best (the web AI) |
| `export_web.py` | writes the trained policy and value networks as float32 weights for the web game (`web/ai/`) |
| `test_football.py` | goal detection vs dense sampling, mirror symmetry, foul rule |

**Observation** (23): own 5 disks, opponent 5 disks and ball `(x, y)` (normalised), plus a kick-off flag.
**Action**: `MultiDiscrete([5, 20, 120])`, i.e. disk, power 5…100 %, angle 0…357° in 3° steps.
**Reward**: +1 / −1 for a goal scored / conceded, −0.3 for a draw (no goal in 60 kicks), −0.01 per kick, plus potential-based shaping on the ball's distance to the opponent's goal. Shaping of this form speeds up learning without changing the optimal policy.
**Opponents** (per point): the other learners' latest snapshot (40 %), its own latest (15 %), and the rest by prioritised fictitious self-play over every league member (all snapshots, heuristic, random), weighted by (1 − p)², where p is the learner's recent score against that member. Opponents it already beats are rarely played, so it can't forget old lessons for free.

A first run with a single learner (latest snapshot 50 %, older 40 %, baselines 10 %) peaked at 53 % of points won against the heuristic around 80M steps, then dropped to 37 % by 190M. It had specialised against its own strategies; the league is meant to prevent that.

```bash
conda activate rl_env
./rl/build.sh                         # compile the engine module (rebuild on each machine: -march=native)
cd rl && python test_football.py
# a two-learner league (run on a cluster node, not a laptop)
PYTHON=$(which python) ./run_long.sh runs/league A B --seed 1 --workers 44 --envs 256 --device cuda --lr-decay
PYTHON=$(which python) ./run_long.sh runs/league B A --seed 2 --workers 44 --envs 256 --device cuda --lr-decay
tensorboard --logdir runs/league      # eval/win_vs_heuristic is the number to watch
```

Throughput: about 2k steps/s on a laptop, about 10k on a 128-thread node (each step is 2 kicks).
The scripted heuristic wins 96 % of points against random play, so beating it is the first milestone.

## Lookahead search (`search.py`)

The policy network picks a kick from one look at the pitch, so its aim is only as good as what it memorised (and 3 degrees on its grid is 26 cm at 5 m). The engine is exact and fast, so the search agent tries kicks instead:
the policy's 160 most likely kicks plus geometric shots through the ball at the goal, the best few refined off the grid; a goal wins, any other outcome is scored by the value network from the opponent's side.
When nothing scores, the 24 best kicks are checked against the opponent's best reply (the same search), and the agent keeps the one that leaves no open shot. The kick-off is precomputed: one of the few that leave no goal even to a much deeper search.

With exact aim the game changes: from almost any position some disk has a straight path through the ball into the goal.
The search wins 100 % of points against the policy alone, the heuristic and the league-v2 models, usually with its first kick after the opponent's kick-off.
Two searches play a real defensive game (points of 10+ kicks). The kick-off is a disadvantage, and the search without the precomputed kick-off learns to foul on purpose (straight into the goal from the kick-off) to hand it over.
