"""Heuristic schedulers, run in the same simulator as the learned agents.

Every policy is a callable (env) -> host index.
"""

from __future__ import annotations

import itertools

import numpy as np

from .env import CloudEnv


def _shortest_queue(env: CloudEnv) -> int:
    return int(np.argmin([env._queued_work(h) + len(h.running) for h in env.hosts]))


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, env: CloudEnv) -> int:
        return int(self.rng.integers(env.n_actions))


class RoundRobin:
    name = "round_robin"

    def __init__(self):
        self.counter = itertools.count()

    def __call__(self, env: CloudEnv) -> int:
        return next(self.counter) % env.n_actions


class FirstFit:
    """Lowest-index host that can start the task now (FCFS-style placement)."""

    name = "first_fit"

    def __call__(self, env: CloudEnv) -> int:
        task = env.current_task()
        for h in env.hosts:
            if h.fits_now(task):
                return h.id
        return _shortest_queue(env)


class LeastLoaded:
    """Spread work: host with the lowest CPU utilisation that fits."""

    name = "least_loaded"

    def __call__(self, env: CloudEnv) -> int:
        task = env.current_task()
        fits = [h for h in env.hosts if h.fits_now(task)]
        if not fits:
            return _shortest_queue(env)
        return min(fits, key=lambda h: h.cpu_used / h.cpu_cap).id


class BestFit:
    """Consolidate: host left with the least free CPU after placement."""

    name = "best_fit"

    def __call__(self, env: CloudEnv) -> int:
        task = env.current_task()
        fits = [h for h in env.hosts if h.fits_now(task)]
        if not fits:
            return _shortest_queue(env)
        return min(fits, key=lambda h: (h.cpu_cap - h.cpu_used - task.cpu) / h.cpu_cap).id


class EnergyGreedy:
    """Host with the smallest marginal power increase (waking a sleeping host
    costs its idle power). A strong hand-written energy baseline."""

    name = "energy_greedy"

    def __call__(self, env: CloudEnv) -> int:
        task = env.current_task()
        fits = [h for h in env.hosts if h.fits_now(task)]
        if not fits:
            return _shortest_queue(env)

        def marginal(h):
            dyn = (h.p_max - h.p_idle) * task.cpu / h.cpu_cap
            wake = (h.p_idle - h.p_sleep) if not h.busy() else 0.0
            return dyn + wake

        return min(fits, key=marginal).id


def all_baselines(seed: int = 0):
    return [RandomPolicy(seed), RoundRobin(), FirstFit(), LeastLoaded(), BestFit(), EnergyGreedy()]
