### 200-task workloads

| Policy | Energy (kWh) | Deadline miss rate | Mean response (min) |
|---|---|---|---|
| `random` | 3.39 | 0.058 | 39.0 |
| `round_robin` | 3.40 | 0.032 | 36.3 |
| `least_loaded` | 3.29 | 0.000 | 32.3 |
| `first_fit` | 2.53 | 0.000 | 32.2 |
| `best_fit` | 2.59 | 0.000 | 32.2 |
| `energy_greedy` | 2.46 | 0.000 | 32.2 |
| `dqn_no_target` | 2.73 ± 0.04 | 0.072 ± 0.060 | 43.4 ± 12.0 |
| `dqn` | 2.82 ± 0.08 | 0.090 ± 0.073 | 45.8 ± 12.7 |
| `ddqn` | 2.73 ± 0.04 | 0.060 ± 0.070 | 40.3 ± 9.4 |
| `dueling_ddqn` | 2.75 ± 0.02 | 0.019 ± 0.011 | 34.6 ± 1.3 |
| `dueling_ddqn_mask` | 2.75 ± 0.04 | 0.000 ± 0.000 | 32.2 ± 0.0 |

### 1000-task workloads

| Policy | Energy (kWh) | Deadline miss rate | Mean response (min) |
|---|---|---|---|
| `random` | 14.67 | 0.157 | 51.3 |
| `round_robin` | 14.68 | 0.140 | 48.1 |
| `least_loaded` | 14.32 | 0.000 | 32.6 |
| `first_fit` | 12.11 | 0.000 | 32.5 |
| `best_fit` | 12.33 | 0.000 | 32.5 |
| `energy_greedy` | 11.66 | 0.000 | 32.5 |
| `dqn_no_target` | 13.61 ± 0.58 | 0.293 ± 0.163 | 265.7 ± 188.7 |
| `dqn` | 13.76 ± 0.63 | 0.282 ± 0.133 | 249.1 ± 204.1 |
| `ddqn` | 13.14 ± 0.25 | 0.175 ± 0.180 | 116.2 ± 110.1 |
| `dueling_ddqn` | 13.17 ± 0.22 | 0.085 ± 0.024 | 55.4 ± 13.8 |
| `dueling_ddqn_mask` | 12.98 ± 0.10 | 0.000 ± 0.000 | 32.5 ± 0.0 |
