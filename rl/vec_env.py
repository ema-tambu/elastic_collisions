"""Batched multiprocess VecEnv: each worker process runs several environments.

SB3's SubprocVecEnv uses one process per environment, so every step costs one
pipe round trip per environment. Our environment steps are short (~0.3 ms), so
that overhead dominates. Here each of `n_workers` processes holds a
DummyVecEnv of several environments and answers for all of them in one
message, cutting the communication per sample by the batch size.
"""
from __future__ import annotations

import multiprocessing as mp

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv
from stable_baselines3.common.vec_env.base_vec_env import CloudpickleWrapper


def _worker(remote, parent_remote, fns: CloudpickleWrapper):
    parent_remote.close()
    venv = DummyVecEnv(fns.var)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                remote.send(venv.step(data))
            elif cmd == "reset":
                seeds, options = data
                venv._seeds, venv._options = list(seeds), list(options)
                remote.send(venv.reset())
            elif cmd == "env_method":
                name, args, kwargs = data
                remote.send(venv.env_method(name, *args, **kwargs))
            elif cmd == "get_attr":
                remote.send(venv.get_attr(data))
            elif cmd == "set_attr":
                remote.send(venv.set_attr(*data))
            elif cmd == "is_wrapped":
                remote.send(venv.env_is_wrapped(data))
            elif cmd == "spaces":
                remote.send((venv.observation_space, venv.action_space))
            elif cmd == "close":
                venv.close()
                remote.close()
                break
    except KeyboardInterrupt:
        pass


class BatchedSubprocVecEnv(VecEnv):
    def __init__(self, env_fns, n_workers: int, start_method: str = "forkserver"):
        n_workers = min(n_workers, len(env_fns))
        self.chunks = [list(c) for c in np.array_split(np.arange(len(env_fns)), n_workers)]
        ctx = mp.get_context(start_method)
        self.remotes, self.processes = [], []
        for chunk in self.chunks:
            remote, work_remote = ctx.Pipe()
            p = ctx.Process(target=_worker, daemon=True,
                            args=(work_remote, remote, CloudpickleWrapper([env_fns[i] for i in chunk])))
            p.start()
            work_remote.close()
            self.remotes.append(remote)
            self.processes.append(p)
        self.remotes[0].send(("spaces", None))
        obs_space, act_space = self.remotes[0].recv()
        super().__init__(len(env_fns), obs_space, act_space)
        self.closed = False

    # --- core API -----------------------------------------------------------
    def step_async(self, actions):
        for remote, chunk in zip(self.remotes, self.chunks):
            remote.send(("step", actions[chunk[0]: chunk[-1] + 1]))

    def step_wait(self):
        results = [remote.recv() for remote in self.remotes]
        obs, rews, dones, infos = zip(*results)
        return (np.concatenate(obs), np.concatenate(rews), np.concatenate(dones),
                [i for chunk in infos for i in chunk])

    def reset(self):
        for remote, chunk in zip(self.remotes, self.chunks):
            remote.send(("reset", ([self._seeds[i] for i in chunk], [self._options[i] for i in chunk])))
        obs = np.concatenate([remote.recv() for remote in self.remotes])
        self._reset_seeds()
        self._reset_options()
        return obs

    def close(self):
        if self.closed:
            return
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.processes:
            p.join()
        self.closed = True

    # --- per-environment helpers (indices are global) -----------------------
    def _targets(self, indices):
        idx = set(self._get_indices(indices))
        return [(r, [i for i in c if i in idx], c) for r, c in zip(self.remotes, self.chunks)
                if any(i in idx for i in c)]

    def _call(self, cmd, data_for, indices):
        out = []
        for remote, sel, chunk in self._targets(indices):
            remote.send((cmd, data_for([i - chunk[0] for i in sel])))
            out.extend(remote.recv())
        return out

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        # DummyVecEnv.env_method takes `indices` as a keyword argument
        return self._call("env_method",
                          lambda local: (method_name, method_args, {**method_kwargs, "indices": local}),
                          indices)

    def get_attr(self, attr_name, indices=None):
        out = []
        for remote, sel, chunk in self._targets(indices):
            remote.send(("get_attr", attr_name))
            values = remote.recv()
            out.extend(values[i - chunk[0]] for i in sel)
        return out

    def set_attr(self, attr_name, value, indices=None):
        for remote, sel, chunk in self._targets(indices):
            remote.send(("set_attr", (attr_name, value, [i - chunk[0] for i in sel])))
            remote.recv()

    def env_is_wrapped(self, wrapper_class, indices=None):
        out = []
        for remote, sel, chunk in self._targets(indices):
            remote.send(("is_wrapped", wrapper_class))
            flags = remote.recv()
            out.extend(flags[i - chunk[0]] for i in sel)
        return out
