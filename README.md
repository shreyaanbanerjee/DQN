# DQN variants for energy-aware cloud scheduling: an ablation in PyTorch

A from-scratch PyTorch implementation and ablation of the DQN improvements proposed in the future-work section (Sec. V) of our paper:

> A. Priya, S. Sachdev, **S. Banerjee**, S. Mittal. *Online Deep Q-Learning for Energy-Aware Cloud Scheduling: A Multiobjective Evaluation Across Workload Scales.* Preprint, under review, 2026.

The paper's scheduler is a vanilla DQN without a separate target network (code: [Samar23dev/EnergyScheduling_Using_RL](https://github.com/Samar23dev/EnergyScheduling_Using_RL), TensorFlow). Its Sec. V proposes Double DQN, a dueling head and feasibility action masking, but doesn't test them. This repo implements them, runs them in an event-driven simulator against six heuristics run in the same simulator, and measures what each one actually contributes.

## Results (5 training seeds × 10 held-out workloads, load 0.6, 10 hosts)

Agents train on 200-task episodes. The 1000-task rows test whether they generalise to longer workloads they never saw.

**1000-task workloads** (mean ± std across training seeds)

| Policy | Energy (kWh) | Deadline miss rate | Mean response (min) |
|---|---|---|---|
| `random` | 14.67 | 0.157 | 51.3 |
| `round_robin` | 14.68 | 0.140 | 48.1 |
| `least_loaded` | 14.32 | 0.000 | 32.6 |
| `first_fit` | 12.11 | 0.000 | 32.5 |
| `best_fit` | 12.33 | 0.000 | 32.5 |
| `energy_greedy` | **11.66** | 0.000 | 32.5 |
| `dqn_no_target` (paper-style) | 13.61 ± 0.58 | 0.293 ± 0.163 | 265.7 ± 188.7 |
| `dqn` (+ target net) | 13.76 ± 0.63 | 0.282 ± 0.133 | 249.1 ± 204.1 |
| `ddqn` (+ double Q) | 13.14 ± 0.25 | 0.175 ± 0.180 | 116.2 ± 110.1 |
| `dueling_ddqn` (+ dueling head) | 13.17 ± 0.22 | 0.085 ± 0.024 | 55.4 ± 13.8 |
| `dueling_ddqn_mask` (+ action masking) | 12.98 ± 0.10 | **0.000 ± 0.000** | 32.5 ± 0.0 |

200-task results are in [`results/results.md`](results/results.md).

![Energy relative to energy_greedy](results/energy_vs_size.png)
![Learning curves](results/learning_curves.png)

### What the ablation shows

1. **Each proposed change helps, mostly on reliability rather than energy.** On unseen 1000-task workloads, the deadline-miss rate falls from 29% to 28%, 18%, 8.5% and then 0% as the target net, Double DQN, the dueling head and masking are added. The spread across seeds shrinks at each step too, which is the instability that Double DQN and the dueling head are meant to fix.
2. **Action masking matters most.** It turns the hard constraint ("don't queue a task when a free host exists") into structure instead of something the agent must learn from reward. It reaches 0 misses on every seed and the lowest energy of the learned agents.
3. **No learned agent beats a good hand-written heuristic on energy.** The `energy_greedy` heuristic (place on the host with the smallest marginal power increase, counting the cost of waking a sleeping host) uses 11% less energy than the best DQN. Even `first_fit` beats every agent. Learned agents do clearly beat random, round-robin and load-spreading policies (by 9–12%). So this setup does not support a claim that DQN outperforms heuristics. That needs either a richer state (e.g. predicted task completions) or a harder environment where greedy rules break down.

### A failure worth documenting: the reward let agents hide cost

My first reward (`--reward v1`) charged energy per decision interval, but charged a deadline miss only when the late task *finished*. Every unmasked variant converged to the same degenerate policy on 19 of 20 seeds (the 20th escaped only partly): put every task on one host (92% deadline misses on 200-task workloads, 98% on 1000-task workloads; [`results/v1_sparse_reward/`](results/v1_sparse_reward/results.md)).

Why: a single busy host draws little power, so per-step reward looked *better* than the best heuristic (−0.30 vs −0.54). The real cost (the backlog's energy and its misses) all landed in the episode's final drain step (−424 vs −33), which γ = 0.95 discounts to nothing. Masking hid the bug, because it never lets a task queue while a free host exists.

The fix (`--reward v2`, the default) moves the cost to when it is caused:
- a queued task is charged as a miss **the moment it can no longer meet its deadline**, not when it finishes;
- a small holding cost is charged per queued task per unit time (by Little's law, proportional to waiting time).

After the fix, per-step reward for the degenerate policy drops to −4.19 and the unmasked agents learn real placement policies.

## Simulator

`cloudsched/env.py`, event-driven, about 250 lines.

- 10 heterogeneous hosts (16 or 32 cores; idle/max power 60/120 W or 100/220 W, scaled by an age factor of 0.8–1.3).
- **Linear power model:** P = P_sleep (5 W) when a host has no work, otherwise P_idle + (P_max − P_idle)·u_cpu. So energy depends on the policy through consolidation (how many hosts are awake) and placement (which hosts do the work).
- Poisson task arrivals at 60% offered CPU load. Tasks use 1/2/4/8 cores with memory, durations of 5–60 min and deadlines of 1.5–4× duration. Each host has a FIFO queue.
- One decision per arriving task. Observation: 7 features per host (CPU and memory use, queue length, awake, fits now, idle power, marginal W/core) plus 4 task features.
- Reward (v2): −(interval energy / normalizer) − 2·(new misses) − 0.05·(queued task-time / mean gap).
- Training, checkpoint and evaluation workloads use disjoint seeds.

**Differences from the paper's experimental setup.** In the original code, reported power follows a fixed curve interpolated by task progress (`power_trend` in `cloud_environment.py`). When the agent picks a full host, a heuristic overrides its choice. And the FCFS/EDF/RR/MOABCQ energy numbers are quoted from a different study's setup. Here, energy is computed from host state, the agent's action is always executed (masking is an explicit, ablated feature), and all baselines run in the same simulator on the same workloads. The numbers are therefore not comparable to the paper's tables.

## Implementation

`cloudsched/agents.py`: one `DQNAgent` with four independent switches.

| Switch | What it changes |
|---|---|
| `target_net` | separate target network, hard-updated every 500 learning steps |
| `double` | target = Q_target(s′, argmaxₐ Q_online(s′, a)) |
| `dueling` | Q = V(s) + A(s,a) − meanₐ A(s,a) |
| `mask` | infeasible hosts excluded when exploring, acting greedily **and** in the bootstrap max over s′ |

Shared settings: 2×128 MLP, Adam with lr 5e-4, Huber loss, gradient clip 10, γ = 0.95, batch 64, 50k replay buffer, ε decaying linearly from 1.0 to 0.05 over 40k steps, 80k environment steps per run.

## Reproduce

```bash
pip install -r requirements.txt
pytest                 # simulator invariants and a learning step for every variant
./run_all.sh           # 25 training runs (about 20 min on 8 CPU cores), then evaluate and plot
```

Train one run: `python train.py --variant dueling_ddqn --seed 0 --reward v2`. Trained weights for all 25 runs are in `runs/`.

## Next steps

- n-step returns and prioritized replay (the rest of Sec. V).
- Task–host attention over hosts, so one network can handle clusters of different sizes.
- Stress tests where greedy placement fails: bursty arrivals, tight deadlines, and wake-up latency for sleeping hosts.
