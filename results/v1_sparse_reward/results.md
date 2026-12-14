### 200-task workloads

| Policy | Energy (kWh) | Deadline miss rate | Mean response (min) |
|---|---|---|---|
| `random` | 3.39 | 0.058 | 39.0 |
| `round_robin` | 3.40 | 0.032 | 36.3 |
| `least_loaded` | 3.29 | 0.000 | 32.3 |
| `first_fit` | 2.53 | 0.000 | 32.2 |
| `best_fit` | 2.59 | 0.000 | 32.2 |
| `energy_greedy` | 2.46 | 0.000 | 32.2 |
| `dqn_no_target` | 3.34 ± 0.07 | 0.921 ± 0.000 | 546.6 ± 0.0 |
| `dqn` | 3.10 ± 0.24 | 0.886 ± 0.070 | 478.3 ± 136.4 |
| `ddqn` | 3.26 ± 0.07 | 0.921 ± 0.000 | 546.6 ± 0.0 |
| `dueling_ddqn` | 3.19 ± 0.00 | 0.921 ± 0.000 | 546.6 ± 0.0 |
| `dueling_ddqn_mask` | 2.73 ± 0.02 | 0.000 ± 0.000 | 32.2 ± 0.0 |

### 1000-task workloads

| Policy | Energy (kWh) | Deadline miss rate | Mean response (min) |
|---|---|---|---|
| `random` | 14.67 | 0.157 | 51.3 |
| `round_robin` | 14.68 | 0.140 | 48.1 |
| `least_loaded` | 14.32 | 0.000 | 32.6 |
| `first_fit` | 12.11 | 0.000 | 32.5 |
| `best_fit` | 12.33 | 0.000 | 32.5 |
| `energy_greedy` | 11.66 | 0.000 | 32.5 |
| `dqn_no_target` | 16.85 ± 0.36 | 0.984 ± 0.000 | 2709.0 ± 0.0 |
| `dqn` | 15.64 ± 1.26 | 0.973 ± 0.022 | 2389.8 ± 638.1 |
| `ddqn` | 16.45 ± 0.36 | 0.984 ± 0.000 | 2709.0 ± 0.0 |
| `dueling_ddqn` | 16.12 ± 0.01 | 0.984 ± 0.000 | 2709.0 ± 0.0 |
| `dueling_ddqn_mask` | 12.95 ± 0.13 | 0.000 ± 0.000 | 32.5 ± 0.0 |
