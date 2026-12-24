"""Calibrate physical shifts and evaluate existing Hopper PPO checkpoints."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import torch
from stable_baselines3 import PPO

from calibrate import evaluate, mean_return


GRIDS = {
    "FRIC": [0.005, 0.01, 0.02, 0.04, 0.08, 0.12, 0.16, 0.2],
    "MASS": [0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25],
    "PUSH": [16.0, 17.0, 18.0, 19.0, 20.0, 22.0, 24.0, 28.0, 32.0],
}
CALIBRATION_SEEDS = {"calibration": range(50_000, 50_020), "holdout": range(51_000, 51_020)}
EVAL_SEEDS = range(53_000, 53_030)
TRAIN_SEEDS = (11, 22, 33)
METHODS = ("NONE", "OBS", "ACT", "DYN", "uniform", "weighted")


def load_policy(path):
    torch.set_num_threads(1)
    return PPO.load(path, device="cpu")


def calibrate_fold(task):
    family, fold = task
    policy = load_policy(Path("results/reference.zip"))
    seeds = CALIBRATION_SEEDS[fold]
    nominal = mean_return(list(evaluate(policy, "NONE", 0, seeds)))
    curve = []
    for severity in GRIDS[family]:
        score = mean_return(list(evaluate(policy, family, severity, seeds)))
        curve.append({"severity": severity, "return": score, "drop": 1 - score / nominal})
    print(f"{family} {fold}: {[round(row['drop'], 2) for row in curve]}", flush=True)
    return family, fold, {"nominal": nominal, "curve": curve}


def evaluate_checkpoint(task, eval_seeds=EVAL_SEEDS):
    method, seed, settings = task
    if method == "randomized":
        directory = "runs/randomized-ppo"
    elif method in ("uniform", "weighted"):
        directory = "runs/ppo-transfer"
    else:
        directory = "results/main_matrix/runs"
    policy = load_policy(Path(directory) / f"{method}-{seed}" / "policy.zip")
    if policy.num_timesteps != 1_000_000 or policy.seed != seed:
        raise ValueError(f"Unexpected checkpoint metadata for {method}-{seed}")
    episodes = []
    for family, severity in settings.items():
        episodes.extend({"method": method, "train_seed": seed, **row}
                        for row in evaluate(policy, family, severity, eval_seeds))
    print(f"Evaluated {method}-{seed}, {len(episodes)} episodes", flush=True)
    return episodes


def summarize(episodes, settings, methods=METHODS):
    outcomes = {}
    for method in methods:
        outcomes[method] = {}
        for family in settings:
            cells = {}
            for seed in TRAIN_SEEDS:
                rows = [r for r in episodes if r["method"] == method and r["family"] == family
                        and r["train_seed"] == seed]
                baseline = [r["episode_return"] for r in episodes if r["method"] == method
                            and r["family"] == "NONE" and r["train_seed"] == seed]
                cells[seed] = {
                    "return": mean_return(rows),
                    "retention": mean_return(rows) / mean(baseline),
                    "steps": mean(r["steps"] for r in rows),
                }
            outcomes[method][family] = {
                "by_seed": cells,
                **{metric: mean(cell[metric] for cell in cells.values())
                   for metric in ("return", "retention", "steps")},
            }
    return outcomes


def plot(outcomes, settings, path):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter

    families = [family for family in settings if family != "NONE"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    x = np.arange(len(families))
    width = 0.72 / len(outcomes)
    colors = dict(zip(METHODS, ("#6B7889", "#90A8BF", "#1E6894", "#447E72", "#D3A071", "#A95030")))
    colors["randomized"] = "#266C98"
    for ax, metric, title in zip(axes, ("return", "retention"),
                                 ("Average episode return", "Return retained vs. own nominal baseline")):
        for i, method in enumerate(outcomes):
            offset = (i - (len(outcomes) - 1) / 2) * width
            ax.bar(x + offset, [outcomes[method][f][metric] for f in families],
                   width, label=method, color=colors[method])
        ax.set(title=title, xticks=x, xticklabels=families)
        ax.grid(axis="y", color="#DEE5E8")
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].legend(ncols=3, fontsize=8)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tasks = [(family, fold) for family in GRIDS for fold in CALIBRATION_SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        calibration = {family: {} for family in GRIDS}
        for family, fold, result in pool.map(calibrate_fold, tasks):
            calibration[family][fold] = result
        settings = {"NONE": 0}
        for family, folds in calibration.items():
            paired_curve = zip(folds["calibration"]["curve"], folds["holdout"]["curve"])
            selected = next((a["severity"] for a, b in paired_curve
                             if min(a["drop"], b["drop"]) >= 0.20), None)
            folds["calibrated"] = selected is not None
            settings[family] = selected if selected is not None else GRIDS[family][-1]
        print(f"Evaluation settings: {settings}", flush=True)
        tasks = [(method, seed, settings) for method in METHODS for seed in TRAIN_SEEDS]
        episodes = [row for batch in pool.map(evaluate_checkpoint, tasks) for row in batch]
    outcomes = summarize(episodes, settings)
    summary = {"settings": settings, "calibration": calibration,
               "calibration_seeds": {k: list(v) for k, v in CALIBRATION_SEEDS.items()},
               "eval_seeds": list(EVAL_SEEDS), "outcomes": outcomes}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.output / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(episodes[0]))
        writer.writeheader()
        writer.writerows(episodes)
    plot(outcomes, settings, args.output / "physical_shifts.png")


if __name__ == "__main__":
    main()
