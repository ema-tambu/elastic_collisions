"""Self-play PPO training.

    python train.py --steps 10_000_000            # laptop: ~16 envs
    tensorboard --logdir runs                       # watch eval/win_vs_heuristic

Every --snapshot-every steps the current policy is frozen and added to the
opponent pool of every environment; every --eval-every steps it plays
deterministic points against the random and heuristic baselines.
"""
from __future__ import annotations

import os
# One thread per process: the environments run in parallel processes, and
# multi-threaded BLAS/torch on top of them oversubscribes the cores (3x slower).
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecMonitor

from agents import HeuristicAgent, PolicyAgent, RandomAgent
from arena import point_win_rate
from env import SelfPlayEnv
from vec_env import BatchedSubprocVecEnv


def make_env(rank: int, seed: int):
    def thunk():
        import torch
        torch.set_num_threads(1)              # one core per environment process
        env = SelfPlayEnv(seed=seed + rank)
        env.reset(seed=seed + rank)
        return env
    return thunk


class SelfPlayCallback(BaseCallback):
    def __init__(self, run_dir, snapshot_every, eval_every, eval_points):
        super().__init__()
        self.run_dir, self.snapshot_every, self.eval_every, self.eval_points = \
            run_dir, snapshot_every, eval_every, eval_points
        self.next_snapshot, self.next_eval = snapshot_every, 0
        self.best = -1.0
        self.won = self.points = 0
        os.makedirs(os.path.join(run_dir, "pool"), exist_ok=True)

    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and "point_won" in info:
                self.points += 1
                self.won += info["point_won"]

        if self.num_timesteps >= self.next_snapshot:
            self.next_snapshot += self.snapshot_every
            path = os.path.join(self.run_dir, "pool", f"snap_{self.num_timesteps:010d}.zip")
            self.model.save(path)
            self.training_env.env_method("add_opponent", path)

        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.eval_every
            self._evaluate()
        return True

    def _evaluate(self):
        me = PolicyAgent(self.model.policy, deterministic=True)
        t = time.time()
        for opp in (RandomAgent(seed=0), HeuristicAgent(seed=0)):
            r = point_win_rate(me, opp, n_points=self.eval_points, seed=1)
            for k, v in r.items():
                self.logger.record(f"eval/{k}_vs_{opp.name}", v)
            if opp.name == "heuristic" and r["win"] > self.best:
                self.best = r["win"]
                self.model.save(os.path.join(self.run_dir, "best_vs_heuristic.zip"))
        if self.points:
            self.logger.record("selfplay/points_won_vs_pool", self.won / self.points)
            self.won = self.points = 0
        self.logger.record("eval/seconds", time.time() - t)
        self.logger.dump(self.num_timesteps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10_000_000)
    ap.add_argument("--envs", type=int, default=32, help="total environments")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                    help="processes; each runs envs/workers environments")
    ap.add_argument("--n-steps", type=int, default=256, help="rollout length per environment")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--torch-threads", type=int, default=4, help="threads for PPO updates")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-decay", action="store_true", help="decay the learning rate linearly to 0")
    ap.add_argument("--run", default=time.strftime("runs/%Y%m%d-%H%M%S"))
    ap.add_argument("--snapshot-every", type=int, default=250_000)
    ap.add_argument("--eval-every", type=int, default=250_000)
    ap.add_argument("--eval-points", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")      # the MLP is tiny: CPU is usually faster
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.torch_threads)
    env = VecMonitor(BatchedSubprocVecEnv([make_env(i, args.seed) for i in range(args.envs)], args.workers))
    model = PPO(
        "MlpPolicy", env,
        n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=5,
        learning_rate=(lambda progress: args.lr * progress) if args.lr_decay else args.lr, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        tensorboard_log=args.run, seed=args.seed, device=args.device, verbose=1,
    )
    print(f"run dir: {args.run} | envs: {args.envs} on {args.workers} workers | params: "
          f"{sum(p.numel() for p in model.policy.parameters()):,}")
    cb = SelfPlayCallback(args.run, args.snapshot_every, args.eval_every, args.eval_points)
    model.learn(total_timesteps=args.steps, callback=cb, tb_log_name="ppo")
    model.save(os.path.join(args.run, "final.zip"))
    env.close()


if __name__ == "__main__":
    main()
