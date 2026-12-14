"""Evaluate every trained agent and every heuristic on held-out workloads of 50-1000 tasks.

Writes results/eval.csv (one row per policy x workload size x training seed x eval seed).
"""

from __future__ import annotations

import csv
import glob
import os

import torch

from cloudsched.agents import DQNAgent
from cloudsched.baselines import all_baselines
from cloudsched.env import CloudEnv
from train import LOAD

SIZES = [50, 100, 200, 500, 1000]
EVAL_SEEDS = range(20_000, 20_010)  # disjoint from training and from train.py's checkpoint seeds


def rollout(env: CloudEnv, choose, n: int, seed: int) -> dict:
    obs = env.reset(n, seed=seed)
    done = False
    while not done:
        obs, _, done = env.step(choose(obs))
    return env.summary()


def main(runs_dir: str = "runs", out: str = "results/eval.csv"):
    torch.set_num_threads(4)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    env = CloudEnv(load=LOAD)
    rows = []

    for pol in all_baselines(seed=0):
        for n in SIZES:
            for s in EVAL_SEEDS:
                rows.append({"policy": pol.name, "kind": "heuristic", "train_seed": 0,
                             "num_tasks": n, "eval_seed": s,
                             **rollout(env, lambda _o, p=pol: p(env), n, s)})

    for path in sorted(glob.glob(os.path.join(runs_dir, "*_s*", "model.pt"))):
        run = os.path.basename(os.path.dirname(path))
        variant, seed = run.rsplit("_s", 1)
        agent = DQNAgent.load(path, env.obs_dim, env.n_actions)
        for n in SIZES:
            for s in EVAL_SEEDS:
                rows.append({"policy": variant, "kind": "dqn", "train_seed": int(seed),
                             "num_tasks": n, "eval_seed": s,
                             **rollout(env, lambda o: agent.act(o, env.action_mask(), greedy=True), n, s)})
        print("evaluated", run, flush=True)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
