"""Publish small, auditable CSVs and figures from completed PPO runs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
METHODS = ["ppo", "lane_reward"]
NAMES = {"ppo": "Standard PPO", "lane_reward": "Lane-reward PPO"}
COLORS = {"ppo": "#526b86", "lane_reward": "#158678"}


def read_csvs(root, filename):
    frames = [pd.read_csv(path) for path in sorted(root.glob(f"*/{filename}"))]
    if not frames:
        raise ValueError(f"No {filename} data in {root}")
    return pd.concat(frames, ignore_index=True)


def summaries(data):
    return (
        data.groupby(["method", "traffic_density"], as_index=False)
        .agg(episodes=("success", "size"), seeds=("train_seed", "nunique"),
             completed=("success", "sum"), success_rate=("success", "mean"),
             collision_rate=("collision", "mean"), out_of_road_rate=("out_of_road", "mean"),
             mean_completion=("completion", "mean"), mean_episode_rmse_m=("lateral_rmse_m", "mean"),
             mean_speed_kmh=("mean_speed_kmh", "mean"))
    )


def metrics_figure(summary, output):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.35), layout="constrained")
    metrics = [("success_rate", "Route success (%)", 100),
               ("collision_rate", "Collision episodes (%)", 100),
               ("mean_episode_rmse_m", "Mean episode lateral RMSE (m)", 1)]
    densities = sorted(summary.traffic_density.unique())
    x = np.arange(len(densities))
    for ax, (column, title, scale) in zip(axes, metrics):
        for offset, method in zip((-0.19, 0.19), METHODS):
            values = summary[summary.method == method].set_index("traffic_density").loc[densities, column]
            bars = ax.bar(x + offset, values * scale, .34, color=COLORS[method], label=NAMES[method])
            ax.bar_label(bars, fmt="%.1f" if scale == 100 else "%.2f", fontsize=9, padding=3)
        ax.set_xticks(x, [f"{d:.0%} traffic" for d in densities])
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.margins(y=.22)
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.12))
    fig.suptitle("Held-out MetaDrive evaluation", fontweight="bold")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def curves_figure(root, output):
    fig, ax = plt.subplots(figsize=(9.2, 4.0), layout="constrained")
    for method in METHODS:
        curves = []
        for path in sorted(root.glob(f"{method}-*/train.csv")):
            data = pd.read_csv(path).sort_values("step")
            data["smooth"] = data.success.rolling(25, min_periods=5).mean()
            data = data.groupby("step", as_index=False).smooth.mean().dropna()
            if not data.empty:
                curves.append(data)
                ax.plot(data.step, data.smooth, color=COLORS[method], alpha=.28, linewidth=1)
        if curves:
            steps = np.linspace(max(data.step.min() for data in curves), min(data.step.max() for data in curves), 120)
            mean = np.mean([np.interp(steps, data.step, data.smooth) for data in curves], axis=0)
            ax.plot(steps, mean, color=COLORS[method], linewidth=2.4, label=NAMES[method])
    ax.set(title="Training route success by environment interactions", xlabel="Environment steps",
           ylabel="Rolling success (25 completed episodes)", ylim=(-.02, 1.02))
    ax.grid(alpha=.24)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def scene_figure(root, seed, output):
    first, second = [
        json.loads((root / f"{method}-{seed}" / "trajectories.json").read_text(encoding="utf-8"))
        for method in METHODS
    ]
    pairs = list(zip(first, second))
    a, b = pairs[0]
    assert (a["scenario"], a["traffic_density"]) == (b["scenario"], b["traffic_density"])
    fig, ax = plt.subplots(figsize=(8.5, 5.2), layout="constrained")
    for lane in a["road"]:
        ax.plot(*np.asarray(lane).T, color="#aaa", linewidth=.5, alpha=.58)
    for trace, method in zip((a, b), METHODS):
        xy = np.asarray(trace["route"])
        ax.plot(*xy.T, linewidth=2.1, color=COLORS[method], label=NAMES[method])
        ax.scatter(*xy[-1], color=COLORS[method], marker="x", s=50)
    ax.set(title=f"Paired route trace · scenario {a['scenario']} · traffic density {a['traffic_density']:.2f}",
           xlabel="World x (m)", ylabel="World y (m)", aspect="equal")
    ax.legend(frameon=False)
    ax.grid(alpha=.15)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def scene_grid(root, seed, output, methods):
    """Render every stored rollout, keeping the two methods on the same road."""
    traces = {}
    for method in methods:
        folder = root / f"{method}-{seed}"
        records = json.loads((folder / "trajectories.json").read_text(encoding="utf-8"))
        traces[method] = {(r["traffic_density"], r["scenario"]): r for r in records}
    keys = sorted(traces[methods[0]])
    if not keys or any(sorted(rows) != keys for rows in traces.values()):
        raise ValueError("Missing traces on one side of comparison")
    n = min(3, len(keys))
    fig, axes = plt.subplots((len(keys)+n-1)//n, n, figsize=(12, 5.1) if n>1 else (8,5),
                             squeeze=False, layout="constrained")
    for ax, key in zip(axes.flat, keys):
        base = traces[methods[0]][key]
        for lane in base["road"]:
            ax.plot(*np.asarray(lane).T, color="#b4c0cc", linewidth=.55)
        for method in methods:
            row = traces[method][key]
            if row["road"] != base["road"] or not np.allclose(row["route"][0], base["route"][0]):
                raise ValueError(f"Different roads or start positions at {key}")
            xy = np.array(row["route"])
            color = COLORS.get(method, "#158678")
            ax.plot(*xy.T, color=color, lw=2.4, label=NAMES.get(method, "Reference PPO"))
            ax.scatter(*xy[-1], marker="x", c=color, s=75, zorder=5, lw=2)
        ax.set_aspect("equal")
        ax.set_title(f"Map {key[1]}    density {key[0]:.2f}", fontsize=12)
        ax.axis("off")
    for ax in list(axes.flat)[len(keys):]:
        ax.set_visible(False)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center",
               frameon=False, ncol=len(methods), fontsize=12)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "report")
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--comparison", choices=("continuous", "transfer"), default="continuous")
    args = parser.parse_args()
    if args.comparison == "transfer":
        METHODS[:] = ["scratch", "warm_start"]
        NAMES.update(scratch="PPO from scratch", warm_start="Warm-start PPO")
        COLORS.update(scratch="#526b86", warm_start="#158678")
    args.output.mkdir(parents=True, exist_ok=True)
    figures = args.figures or args.output
    figures.mkdir(parents=True, exist_ok=True)
    data = read_csvs(args.runs, "eval.csv")
    reference = data[data.method == "reference"]
    if not reference.empty:
        reference.to_csv(args.output / "reference.csv", index=False, float_format="%.6f")
        scene_grid(args.runs, int(reference.train_seed.min()), figures / "reference.png", ["reference"])
    pair = data[data.method.isin(METHODS)].sort_values(["method", "train_seed", "traffic_density", "scenario_seed"])
    keys = ["train_seed", "scenario_seed", "traffic_density"]
    if pair.empty or pair.duplicated([*keys, "method"]).any():
        raise ValueError("Missing or duplicate paired evaluations")
    matched = pair.pivot(index=keys, columns="method", values=["success", "collision", "completion", "lateral_rmse_m","out_of_road"])
    if len(matched.columns) != 10 or matched.isna().any().any():
        raise ValueError("Both methods must be evaluated on all matched scenarios")
    baseline, optimized = METHODS
    deltas = matched.xs(optimized, level="method", axis=1) - matched.xs(baseline, level="method", axis=1)
    deltas.add_suffix("_delta").to_csv(args.output / "paired.csv", float_format="%.6f")
    pair.to_csv(args.output / "runs.csv", index=False, float_format="%.6f")
    summary = summaries(pair)
    summaries(pair.assign(traffic_density="all")).to_csv(args.output / "overall.csv", index=False, float_format="%.8f")
    summary.to_csv(args.output / "summary.csv", index=False, float_format="%.6f")
    pair.groupby(["method", "train_seed", "traffic_density"])[["success", "collision", "completion", "lateral_rmse_m"]].mean().to_csv(
        args.output / "by-seed.csv", float_format="%.6f")
    train = pd.concat([pd.read_csv(p).assign(method=p.parent.name.rsplit("-",1)[0],
                        train_seed=int(p.parent.name.rsplit("-",1)[1]))
                       for p in sorted(args.runs.glob("*/train.csv"))], ignore_index=True)
    train.to_csv(args.output / "training.csv", index=False, float_format="%.6f")
    metadata = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.runs.glob("*/run.json"))]
    budgets = pd.DataFrame(metadata).query("method in @METHODS")
    if budgets.groupby("train_seed")[["realized_steps", "workers"]].nunique().gt(1).any().any():
        raise ValueError("Paired variants used different training budgets")
    pd.DataFrame(metadata).to_csv(args.output / "training-budget.csv", index=False, float_format="%.3f")
    metrics_figure(summary, figures / "held-out-results.png")
    curves_figure(args.runs, figures / "training-success.png")
    scene_figure(args.runs, int(pair.train_seed.min()), figures / "paired-route.png")
    for seed in sorted(pair.train_seed.unique()):
        scene_grid(args.runs, seed, figures / f"scenes-{seed}.png", METHODS)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
