"""Sweep nine positive magnitudes per family against a frozen PPO reference."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
from contextlib import closing
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import PPO

from hopper_env import FIELDS, make_env


FAMILIES = tuple(family for family in FIELDS if family != "NONE")


def evaluate(policy, family, severity, seeds):
    with closing(make_env(family, severity)) as env:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            total = nominal_total = length = 0
            while True:
                action, _ = policy.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total += reward
                nominal_total += info["nominal_reward"]
                length += 1
                if terminated or truncated:
                    break
            yield {
                "family": family, "severity": severity, "eval_seed": seed,
                "episode_return": float(total), "nominal_reward_sum": float(nominal_total),
                "steps": length, "terminated": terminated, "truncated": truncated,
            }


def mean_return(rows, field="episode_return"):
    value = float(np.mean([row[field] for row in rows]))
    if not np.isfinite(value):
        raise ValueError(f"Nonfinite {field}; investigate the checkpoint and grid")
    return value


def save_curve(results, baseline, threshold, path):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for ax, (family, result) in zip(axes.flat, results.items()):
        points = result["curve"]
        x = [point["severity"] for point in points]
        ax.plot(x, [point["mean_return"] for point in points], "o-", label="Delivered reward")
        if family == "REW":
            ax.plot(x, [point["mean_nominal_reward"] for point in points],
                    "--", label="Without reward noise")
        ax.axhline(baseline, color="0.55", linestyle=":", label="Nominal baseline")
        ax.axhline(threshold, color="tab:red", linestyle="--", label="80% of baseline")
        status = "threshold not reached"
        if result["severity"] is not None:
            status = "threshold reached"
            ax.axvline(result["severity"], color="tab:green", alpha=0.6,
                       label="First crossing in this cohort")
        ax.set(xscale="log", title=f"{family} ({status})",
               xlabel="Gaussian standard deviation", ylabel="Mean episode return")
        ax.legend(fontsize=7)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--grid", type=Path, default=Path(__file__).with_name("severity_grid.json"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--eval-seed", type=int, default=10_000)
    parser.add_argument("--output", type=Path, default=Path("runs/calibration"))
    args = parser.parse_args()
    if args.episodes < 1 or args.eval_seed < 0:
        parser.error("Specify a positive episode count and a nonnegative eval seed")
    grid = json.loads(args.grid.read_text(encoding="utf-8"))
    if set(grid) != set(FAMILIES):
        parser.error(f"Grid must contain exactly {FAMILIES}")
    for family in FAMILIES:
        values = grid[family]
        if (len(values) != 9 or sorted(set(values)) != values
                or not all(np.isfinite(value) and value > 0 for value in values)):
            parser.error(f"{family} must have nine strictly increasing positive finite values")

    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    torch.set_num_threads(1)
    policy = PPO.load(args.checkpoint, device="cpu")
    seeds = list(range(args.eval_seed, args.eval_seed + args.episodes))
    episodes = list(evaluate(policy, "NONE", 0.0, seeds))
    baseline = mean_return(episodes)
    if baseline <= 0:
        parser.error(f"Nominal mean {baseline:.3f} must be positive for a relative-drop threshold")
    threshold = 0.8 * baseline
    print(f"Nominal mean {baseline:.3f}; target at or below {threshold:.3f}", flush=True)

    results = {}
    for family in FAMILIES:
        curve = []
        for severity in grid[family]:
            rows = list(evaluate(policy, family, severity, seeds))
            episodes.extend(rows)
            score = mean_return(rows)
            curve.append({"severity": severity, "mean_return": score,
                          "mean_nominal_reward": mean_return(rows, "nominal_reward_sum")})
            print(f"{family:3} sigma={severity:7g} mean={score:9.3f}", flush=True)
        selected = next((point["severity"] for point in curve if point["mean_return"] <= threshold), None)
        factor, field = FIELDS[family]
        results[family] = {"noise_factor": factor, "severity_field": field,
                           "severity": selected, "status": "selected" if selected is not None
                           else "did_not_cross", "curve": curve}

    args.output.mkdir(parents=True)
    summary = {
        "environment": "Hopper-v5", "baseline_mean": baseline, "threshold_mean": threshold,
        "epsilon": 0.2, "episodes_per_point": args.episodes, "eval_seeds": seeds,
        "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "reference_steps": policy.num_timesteps, "reference_seed": policy.seed,
        "versions": {dist: importlib.metadata.version(dist)
                     for dist in ("gymnasium", "mujoco", "stable-baselines3", "torch", "numpy")},
        "families": results,
    }
    save_curve(results, baseline, threshold, args.output / "calibration.png")
    with (args.output / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(episodes[0]))
        writer.writeheader()
        writer.writerows(episodes)
    (args.output / "calibration.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
