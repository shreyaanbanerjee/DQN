"""Train one DQN variant with one seed.

    python train.py --variant dueling_ddqn_mask --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from cloudsched.agents import VARIANTS, DQNAgent
from cloudsched.env import CloudEnv

LOAD = 0.6
TRAIN_TASKS = 200  # tasks per training episode
EVAL_SEEDS = range(10_000, 10_005)  # held out, never used in training


def evaluate(agent: DQNAgent, env: CloudEnv, num_tasks: int, seeds) -> dict:
    out = []
    for s in seeds:
        obs = env.reset(num_tasks, seed=s)
        done = False
        while not done:
            obs, _, done = env.step(agent.act(obs, env.action_mask(), greedy=True))
        out.append(env.summary())
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=60_000)
    p.add_argument("--out", default="runs")
    p.add_argument("--reward", choices=["v1", "v2"], default="v2")
    args = p.parse_args()

    torch.set_num_threads(1)
    cfg = VARIANTS[args.variant]
    env = CloudEnv(load=LOAD, reward=args.reward)
    agent = DQNAgent(env.obs_dim, env.n_actions, cfg, seed=args.seed)
    run_dir = os.path.join(args.out, f"{args.variant}_s{args.seed}")
    os.makedirs(run_dir, exist_ok=True)

    curve, episode, t0 = [], 0, time.time()
    while agent.env_steps < args.steps:
        # training seeds: disjoint from evaluation seeds
        obs = env.reset(TRAIN_TASKS, seed=args.seed * 100_000 + episode)
        mask, done, ep_ret = env.action_mask(), False, 0.0
        while not done:
            a = agent.act(obs, mask)
            obs2, r, done = env.step(a)
            mask2 = env.action_mask() if not done else np.ones(env.n_actions, bool)
            agent.observe(obs, a, r, obs2, done, mask2)
            obs, mask, ep_ret = obs2, mask2, ep_ret + r
        episode += 1
        if episode % 25 == 0:
            ev = evaluate(agent, env, TRAIN_TASKS, EVAL_SEEDS)
            curve.append({"env_steps": agent.env_steps, "episode": episode,
                          "train_return": ep_ret, "epsilon": agent.epsilon(), **ev})
            print(f"[{args.variant} s{args.seed}] step {agent.env_steps:>6} "
                  f"eps {agent.epsilon():.2f} energy {ev['energy_kwh']:.2f} kWh "
                  f"miss {ev['deadline_miss_rate']:.3f} ({time.time() - t0:.0f}s)", flush=True)

    agent.save(os.path.join(run_dir, "model.pt"))
    with open(os.path.join(run_dir, "curve.json"), "w") as f:
        json.dump(curve, f, indent=1)


if __name__ == "__main__":
    main()
