# Self-play RL for disk football

A single PPO agent learns the web game by playing against frozen copies of itself.
Physics is the same exact C++ engine, called through pybind11.

| file | what |
|---|---|
| `football.py` | rules (turns, goals, kick-off foul) and the canonical frame: every team "attacks +x" |
| `env.py` | Gymnasium env: one step = my kick + the opponent's reply; episode = one point |
| `agents.py` | random, scripted heuristic, and trained-policy agents |
| `arena.py` | matches / win rates between agents |
| `train.py` | PPO self-play (SB3), opponent snapshot pool, evaluation vs baselines |
| `test_football.py` | goal detection vs dense sampling, mirror symmetry, foul rule |

**Observation** (23): own 5 disks, opponent 5 disks and ball `(x, y)` (normalised), plus a kick-off flag.
**Action**: `MultiDiscrete([5, 20, 120])`, i.e. disk, power 5…100 %, angle 0…357° in 3° steps.
**Reward**: +1 / −1 for a goal scored / conceded, −0.01 per kick, plus potential-based shaping on the ball's distance to the opponent's goal. Shaping of this form speeds up learning without changing the optimal policy.
**Opponents**: the latest snapshot (50 %), older snapshots (40 %), and random/heuristic (10 %).

```bash
conda activate rl_env
./rl/build.sh                         # compile the engine module (rebuild on each machine: -march=native)
cd rl && python test_football.py
python train.py --steps 10_000_000 --envs 8
tensorboard --logdir runs             # eval/win_vs_heuristic is the number to watch
```

Throughput is about 2k steps/s on a laptop (each step is 2 kicks). The limit is process-to-process communication, not physics.
The scripted heuristic wins 96 % of points against random play, so beating it is the first milestone.
