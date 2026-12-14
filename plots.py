"""Make figures and a markdown results table from results/eval.csv and runs/*/curve.json."""

from __future__ import annotations

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ORDER = ["random", "round_robin", "least_loaded", "first_fit", "best_fit", "energy_greedy",
         "dqn_no_target", "dqn", "ddqn", "dueling_ddqn", "dueling_ddqn_mask"]
DQN_ORDER = ORDER[6:]


def per_train_seed(df: pd.DataFrame) -> pd.DataFrame:
    # average over eval workloads first, so the spread we report is across training seeds
    return df.groupby(["policy", "kind", "train_seed", "num_tasks"], as_index=False).mean(numeric_only=True)


def results_table(df: pd.DataFrame, n: int) -> str:
    d = per_train_seed(df[df.num_tasks == n])
    g = d.groupby("policy")
    rows = ["| Policy | Energy (kWh) | Deadline miss rate | Mean response (min) |",
            "|---|---|---|---|"]
    for p in ORDER:
        if p not in g.groups:
            continue
        x = g.get_group(p)
        def fmt(col, prec):
            m, s = x[col].mean(), x[col].std(ddof=0)
            return f"{m:.{prec}f} ± {s:.{prec}f}" if len(x) > 1 else f"{m:.{prec}f}"
        rows.append(f"| `{p}` | {fmt('energy_kwh', 2)} | {fmt('deadline_miss_rate', 3)} | "
                    f"{fmt('mean_response_min', 1)} |")
    return "\n".join(rows)


def plot_energy_vs_size(df: pd.DataFrame, out: str):
    d = per_train_seed(df)
    ref = d[d.policy == "energy_greedy"].set_index("num_tasks")["energy_kwh"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for p in ORDER:
        x = d[d.policy == p]
        if x.empty:
            continue
        g = x.groupby("num_tasks")["energy_kwh"]
        m, s = g.mean(), g.std(ddof=0).fillna(0)
        rel = (m / ref.loc[m.index] - 1) * 100
        rel_s = s / ref.loc[m.index] * 100
        style = "--" if p in DQN_ORDER else ":"
        ax.errorbar(m.index, rel, yerr=rel_s, label=p, linestyle=style, marker="o", capsize=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Tasks per workload (held-out seeds)")
    ax.set_ylabel("Energy vs energy_greedy (%)")
    ax.set_title("Energy relative to the best hand-written heuristic (lower is better)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_learning_curves(runs_dir: str, out: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for v in DQN_ORDER:
        curves = []
        for path in glob.glob(os.path.join(runs_dir, f"{v}_s*", "curve.json")):
            if os.path.basename(os.path.dirname(path)).rsplit("_s", 1)[0] != v:
                continue
            with open(path) as f:
                curves.append(pd.DataFrame(json.load(f)))
        if not curves:
            continue
        n = min(len(c) for c in curves)
        steps = curves[0]["env_steps"].values[:n]
        for ax, col in zip(axes, ["energy_kwh", "deadline_miss_rate"]):
            arr = np.stack([c[col].values[:n] for c in curves])
            m, s = arr.mean(0), arr.std(0)
            ax.plot(steps, m, label=v)
            ax.fill_between(steps, m - s, m + s, alpha=0.15)
    axes[0].set_ylabel("Energy on held-out 200-task workloads (kWh)")
    axes[1].set_ylabel("Deadline miss rate")
    for ax in axes:
        ax.set_xlabel("Environment steps")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Learning curves (mean ± std over 5 training seeds)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(runs_dir="runs", csv_path="results/eval.csv", out_dir="results"):
    df = pd.read_csv(csv_path)
    plot_energy_vs_size(df, os.path.join(out_dir, "energy_vs_size.png"))
    plot_learning_curves(runs_dir, os.path.join(out_dir, "learning_curves.png"))
    md = []
    for n in [200, 1000]:
        md.append(f"### {n}-task workloads\n\n{results_table(df, n)}\n")
    with open(os.path.join(out_dir, "results.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
