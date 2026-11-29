"""League self-play PPO training.

Several independent learners (different seeds, separate processes) share a
league directory:

    LEAGUE/<name>/pool/snap_*.zip   frozen snapshots of learner <name>

Each episode a learner plays an opponent drawn from
    p_peer  the latest snapshot of another learner (they chase each other),
    p_self  its own latest snapshot,
    rest    prioritised fictitious self-play (PFSP) over every league member
            (all snapshots of all learners + heuristic + random), weighted by
            (1 - p)^2 with p = this learner's recent score against the member:
            opponents it beats are rarely played, ones it loses to often.
This keeps old strategies (and the heuristic) in play, so beating the current
opponent by forgetting earlier lessons doesn't pay (AlphaStar-style league).

    python train.py --league runs/league-v2 --name A --peers B --seed 1
    python train.py --league runs/league-v2 --name B --peers A --seed 2
"""
from __future__ import annotations

import os
# One thread per process: the environments run in parallel processes, and
# multi-threaded BLAS/torch on top of them oversubscribes the cores (3x slower).
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecMonitor

from agents import HeuristicAgent, PolicyAgent, RandomAgent, load_policy
from arena import point_win_rate
from env import SelfPlayEnv
from vec_env import BatchedSubprocVecEnv


def make_env(rank: int, seed: int, draw_penalty: float):
    def thunk():
        import torch
        torch.set_num_threads(1)              # one core per environment process
        env = SelfPlayEnv(seed=seed + rank, draw_penalty=draw_penalty)
        env.reset(seed=seed + rank)
        return env
    return thunk


def _pool(league, name):
    return sorted(glob.glob(os.path.join(league, name, "pool", "snap_*.zip")))


def _thin(paths, keep):
    """At most `keep` snapshots: the 10 latest plus evenly spaced older ones."""
    if len(paths) <= keep:
        return paths
    old = paths[:-10]
    idx = np.linspace(0, len(old) - 1, keep - 10).round().astype(int)
    return [old[i] for i in sorted(set(idx))] + paths[-10:]


class LeagueCallback(BaseCallback):
    def __init__(self, args):
        super().__init__()
        self.a = args
        self.dir = os.path.join(args.league, args.name)
        os.makedirs(os.path.join(self.dir, "pool"), exist_ok=True)
        self.next_snapshot, self.next_eval, self.next_refresh = args.snapshot_every, 0, 0
        self.best_file = os.path.join(self.dir, "best_vs_heuristic.txt")
        self.best = float(open(self.best_file).read()) if os.path.exists(self.best_file) else -1.0
        self.score = {}           # member -> [decayed points scored, decayed games]
        self.refs = {}            # extra fixed evaluation opponents: name -> agent
        for ref in args.eval_ref or []:
            self.refs[os.path.basename(ref).removesuffix(".zip")] = PolicyAgent(ref, deterministic=False)

    def _on_training_start(self):
        # also right when resuming: next snapshot on the grid, evaluate at once
        t, every = self.num_timesteps, self.a.snapshot_every
        self.next_snapshot = (t // every + 1) * every
        self.next_eval = self.next_refresh = t

    # ------------------------------------------------------------------
    def _on_step(self) -> bool:
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and "opponent" in info:
                s = self.score.setdefault(info["opponent"], [0.0, 0.0])
                s[0] = s[0] * self.a.pfsp_decay + info["outcome"]
                s[1] = s[1] * self.a.pfsp_decay + 1.0
        t = self.num_timesteps
        if t >= self.next_snapshot:
            self.next_snapshot += self.a.snapshot_every
            tmp = os.path.join(self.dir, "pool", f".tmp_{t:010d}.zip")    # atomic: peers glob snap_*
            self.model.save(tmp)
            os.replace(tmp, os.path.join(self.dir, "pool", f"snap_{t:010d}.zip"))
            self.next_refresh = 0
        if t >= self.next_refresh:
            self.next_refresh = t + self.a.refresh_every
            self._refresh()
        if t >= self.next_eval:
            self.next_eval += self.a.eval_every
            self._evaluate()
        return True

    def _rate(self, member):
        w, n = self.score.get(member, (0.0, 0.0))
        return (w + 1.0) / (n + 2.0)                       # prior: 50%

    def _refresh(self):
        own = _pool(self.a.league, self.a.name)
        peers = [_pool(self.a.league, p) for p in self.a.peers]
        members = ["random", "heuristic"] + _thin(own, self.a.max_pool)
        for p in peers:
            members += _thin(p, self.a.max_pool)
        for pattern in self.a.fixed or []:                 # frozen outside opponents
            members += _thin(sorted(glob.glob(pattern)), self.a.max_pool)
        probs = {m: 0.0 for m in members}
        pfsp = np.array([(1.0 - self._rate(m)) ** 2 for m in members]) + 1e-3
        mass = 1.0
        latest_peers = [p[-1] for p in peers if p]
        if latest_peers:
            for m in latest_peers:
                probs[m] += self.a.p_peer / len(latest_peers)
            mass -= self.a.p_peer
        if own:
            probs[own[-1]] += self.a.p_self
            mass -= self.a.p_self
        for m, w in zip(members, pfsp / pfsp.sum()):
            probs[m] += mass * w
        self.training_env.env_method("set_opponents", list(probs), list(probs.values()))
        self.logger.record("league/members", len(members))
        self.logger.record("league/p_heuristic", probs["heuristic"])
        self.logger.record("league/rate_vs_heuristic", self._rate("heuristic"))
        if latest_peers:
            self.logger.record("league/rate_vs_peer_latest", np.mean([self._rate(m) for m in latest_peers]))

    def _evaluate(self):
        me = PolicyAgent(self.model.policy, deterministic=True)
        t = time.time()
        # opponents play stochastically: two deterministic policies would replay
        # the same few points over and over
        opps = [RandomAgent(seed=0), HeuristicAgent(seed=0)]
        for p in self.a.peers:
            pool = _pool(self.a.league, p)
            if pool:
                opps.append(PolicyAgent(load_policy(pool[-1]), deterministic=False, name=f"peer_{p}"))
        for name, agent in self.refs.items():
            agent.name = name
            opps.append(agent)
        for opp in opps:
            r = point_win_rate(me, opp, n_points=self.a.eval_points, seed=1)
            for k, v in r.items():
                self.logger.record(f"eval/{k}_vs_{opp.name}", v)
            if opp.name == "heuristic" and r["win"] > self.best:
                self.best = r["win"]
                self.model.save(os.path.join(self.dir, "best_vs_heuristic.zip"))
                with open(self.best_file, "w") as f:
                    f.write(str(self.best))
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
    ap.add_argument("--league", default="runs/league", help="shared league directory")
    ap.add_argument("--name", default="A", help="this learner's name in the league")
    ap.add_argument("--peers", default="", help="comma-separated names of the other learners")
    ap.add_argument("--p-peer", type=float, default=0.4, help="share of games vs the peers' latest")
    ap.add_argument("--p-self", type=float, default=0.15, help="share of games vs own latest")
    ap.add_argument("--pfsp-decay", type=float, default=0.999, help="per-game decay of PFSP scores")
    ap.add_argument("--max-pool", type=int, default=60, help="snapshots per learner in the league")
    ap.add_argument("--draw-penalty", type=float, default=0.3)
    ap.add_argument("--snapshot-every", type=int, default=2_000_000)
    ap.add_argument("--refresh-every", type=int, default=500_000, help="re-read pools / PFSP weights")
    ap.add_argument("--eval-every", type=int, default=5_000_000)
    ap.add_argument("--eval-points", type=int, default=400)
    ap.add_argument("--eval-ref", action="append", help="extra fixed opponent (.zip) for evaluation")
    ap.add_argument("--fixed", action="append", help="glob of frozen models added to the league (PFSP-weighted)")
    ap.add_argument("--resume", help="snapshot (.zip) to continue from; --steps stays the total")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")      # the MLP is tiny: CPU is usually faster
    args = ap.parse_args()
    args.peers = [p for p in args.peers.split(",") if p]
    run = os.path.join(args.league, args.name)

    import torch
    torch.set_num_threads(args.torch_threads)
    env = VecMonitor(BatchedSubprocVecEnv([make_env(i, 1000 * args.seed, args.draw_penalty) for i in range(args.envs)], args.workers))
    lr = (lambda progress: args.lr * progress) if args.lr_decay else args.lr
    if args.resume:
        # same network, optimiser state and step count; the learning-rate
        # schedule keeps decaying towards --steps
        model = PPO.load(args.resume, env=env, device=args.device,
                         custom_objects={"learning_rate": lr, "lr_schedule": lr},
                         n_steps=args.n_steps, batch_size=args.batch_size, tensorboard_log=run)
        print(f"resumed from {args.resume} at {model.num_timesteps:,} steps")
    else:
        model = PPO(
            "MlpPolicy", env,
            n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=5,
            learning_rate=lr, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
            tensorboard_log=run, seed=args.seed, device=args.device, verbose=1,
        )
    print(f"learner {args.name} (peers {args.peers}) in {args.league} | envs: {args.envs} on {args.workers} workers | params: "
          f"{sum(p.numel() for p in model.policy.parameters()):,}")
    cb = LeagueCallback(args)
    model.learn(total_timesteps=args.steps - model.num_timesteps, callback=cb, tb_log_name="ppo",
                reset_num_timesteps=not args.resume)
    model.save(os.path.join(run, "final.zip"))
    env.close()


if __name__ == "__main__":
    main()
