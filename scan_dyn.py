"""Measure DYN sweep returns and per-checkpoint nominal return retention."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from statistics import mean

import torch
from stable_baselines3 import PPO

from calibrate import evaluate, mean_return


METHODS = ("uniform", "weighted")
COLORS = {"uniform": "#246989", "weighted": "#AF4C26"}


def scan_checkpoint(path, magnitudes, eval_seeds):
    run = json.loads((path / "run.json").read_text(encoding="utf-8"))
    checkpoint = path / "policy.zip"
    torch.set_num_threads(1)
    policy = PPO.load(checkpoint, device="cpu")
    if policy.num_timesteps != run["steps"] or policy.seed != run["train_seed"]:
        raise ValueError(f"Checkpoint and run metadata differ in {path}")
    if run["train_families"] != ["OBS", "ACT"]:
        raise ValueError(f"Expected OBS and ACT training in {path}")
    episodes = []
    curve = []
    for sigma in magnitudes:
        family = "DYN" if sigma else "NONE"
        rows = list(evaluate(policy, family, sigma, eval_seeds))
        episodes.extend({"method": run["method"], "train_seed": run["train_seed"], **row}
                        for row in rows)
        curve.append({"sigma": sigma, "mean_return": mean_return(rows)})
    baseline = curve[0]["mean_return"]
    if baseline <= 0:
        raise ValueError(f"A positive nominal return is needed to compute retention in {path}")
    for point in curve:
        point["retention"] = point["mean_return"] / baseline
    print(f"{path.name}: nominal mean {baseline:.2f}; evaluated {len(episodes)} episodes", flush=True)
    return {
        "method": run["method"], "train_seed": run["train_seed"],
        "training_steps": policy.num_timesteps,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "curve": curve,
    }, episodes


def summarize(runs, train_seeds, magnitudes):
    by_run = {(run["method"], run["train_seed"]): run for run in runs}
    points = []
    for i, sigma in enumerate(magnitudes):
        pairs = []
        for seed in train_seeds:
            u, w = (by_run[method, seed]["curve"][i] for method in METHODS)
            u0, w0 = (by_run[method, seed]["curve"][0]["mean_return"] for method in METHODS)
            retention_difference = w["retention"] - u["retention"]
            # Symmetric product decomposition R = nominal return × retention.
            pairs.append({
                "train_seed": seed,
                "return_difference": w["mean_return"] - u["mean_return"],
                "retention_difference": retention_difference,
                "baseline_component": mean([u["retention"], w["retention"]]) * (w0 - u0),
                "retention_component": mean([u0, w0]) * retention_difference,
            })
        averages = {
            method: {field: mean(by_run[method, seed]["curve"][i][field] for seed in train_seeds)
                     for field in ("mean_return", "retention")}
            for method in METHODS
        }
        differences = {field: mean(pair[field] for pair in pairs)
                       for field in ("return_difference", "retention_difference",
                                     "baseline_component", "retention_component")}
        points.append({"sigma": sigma, **averages, **differences, "pairs": pairs})
    return points


def plot(runs, points, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 1, figsize=(8.8, 7.1), sharex=True, layout="constrained")
    x = range(len(points))
    for ax, field, title, ylabel in [
        (axes[0], "mean_return", "Absolute performance", "Mean episode return"),
        (axes[1], "retention", "Performance relative to each checkpoint's own baseline", "Return retained"),
    ]:
        for method, label in [("uniform", "Uniform PPO"), ("weighted", "Weighted PPO")]:
            for run in runs:
                if run["method"] == method:
                    ax.plot(x, [point[field] for point in run["curve"]],
                            color=COLORS[method], alpha=0.25, linewidth=1)
            ax.plot(x, [point[method][field] for point in points], "o-", color=COLORS[method],
                    label=label, linewidth=2.2, markersize=4)
        ax.grid(axis="y", color="#e4e8ec")
        ax.set(title=title, ylabel=ylabel)
        ax.spines[["top", "right"]].set_visible(False)
    if any(point["sigma"] == 0.64 for point in points):
        original = next(i for i, point in enumerate(points) if point["sigma"] == 0.64)
        for ax in axes:
            ax.axvline(original, color="#838c94", linestyle=":", zorder=0)
    axes[0].legend(frameon=False)
    axes[1].axhline(1, color="#838c94", linestyle="--", zorder=0)
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[1].set_xticks(x, [f"{point['sigma']:g}" for point in points])
    axes[1].set_xlabel("DYN strength (σ), discrete grid")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=Path("runs/ppo-transfer"))
    parser.add_argument("--output", type=Path, default=Path("results/dyn_scan"))
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--eval-seed", type=int, default=40_000)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.episodes < 1 or args.eval_seed < 0 or not 1 <= args.workers <= 6:
        parser.error("Use positive episode counts, a nonnegative seed, and 1 to 6 workers")
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    train_seeds = (11, 22, 33)
    grid_path = Path(__file__).with_name("severity_grid.json")
    magnitudes = [0.0, *json.loads(grid_path.read_text(encoding="utf-8"))["DYN"]]
    eval_seeds = list(range(args.eval_seed, args.eval_seed + args.episodes))
    paths = [args.checkpoints / f"{method}-{seed}" for method in METHODS for seed in train_seeds]
    for path in paths:
        if not (path / "policy.zip").is_file():
            parser.error(f"Missing checkpoint at {path}")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scanned = list(pool.map(scan_checkpoint, paths, repeat(magnitudes), repeat(eval_seeds)))
    runs, episode_batches = zip(*scanned)
    points = summarize(runs, train_seeds, magnitudes)
    args.output.mkdir(parents=True)
    with (args.output / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(episode_batches[0][0]))
        writer.writeheader()
        for rows in episode_batches:
            writer.writerows(rows)
    payload = {"eval_seeds": eval_seeds, "train_seeds": train_seeds,
               "severity_grid": magnitudes, "runs": runs, "points": points}
    (args.output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    plot(runs, points, args.output / "dyn_scan.png")


if __name__ == "__main__":
    main()
