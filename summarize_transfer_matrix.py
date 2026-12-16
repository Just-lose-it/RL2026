"""Summarize the single-perturbation transfer matrix.

Reads the collected `eval_<test_family>.csv` files produced by
`main_matrix.py collect` (one file per test condition, each row an episode of a
`train_family x train_seed x test_family` cell) and writes `summary.json`,
`heatmap.png`, `transfer_ratios.csv` and `negative_transfer.csv`.

Required CSV columns: train_family, test_family, train_seed, eval_seed,
episode_return, nominal_reward_sum, terminated, truncated. Optional diagnostic
columns (end_torso_height, gait_regularity, gait_detected) are carried through
when present.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REQUIRED = ("train_family", "test_family", "train_seed", "eval_seed",
            "episode_return", "nominal_reward_sum", "terminated", "truncated")
DIAGNOSTICS = ("end_torso_height", "gait_regularity", "gait_detected")
CANONICAL = ("NONE", "OBS", "ACT", "DYN", "REW")
EPSILON = 1.0


def bootstrap_ci(samples, statistic, rng, draws=10000):
    """Percentile bootstrap over the seed-level units in `samples`."""
    estimates = []
    n = len(samples)
    for _ in range(draws):
        resample = [samples[i] for i in rng.integers(0, n, n)]
        value = statistic(resample)
        if value is not None and math.isfinite(value):
            estimates.append(value)
    if len(estimates) < 2:
        return None
    low, high = np.percentile(estimates, [2.5, 97.5])
    return {"low": float(low), "high": float(high), "valid": len(estimates)}


def read_eval(path, test_family):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No rows in {path}")
    missing = [column for column in REQUIRED if column not in rows[0]]
    if missing:
        raise ValueError(f"Missing columns {missing} in {path}")
    if any(row["test_family"] != test_family for row in rows):
        raise ValueError(f"test_family does not match file name {path.name}")
    return rows


def save_heatmap(matrix, families, path):
    data = np.array([[matrix[train][test] for test in families] for train in families])
    fig, ax = plt.subplots(figsize=(6.6, 5.4), layout="constrained")
    im = ax.imshow(data, cmap="viridis", aspect="auto")
    span = data.max() - data.min()
    for i in range(len(families)):
        for j in range(len(families)):
            shade = (data[i, j] - data.min()) / (span + 1e-12)
            ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center",
                    color="black" if shade > 0.55 else "white")
    ax.set_xticks(range(len(families)), families)
    ax.set_yticks(range(len(families)), families)
    ax.set_xlabel("Test perturbation")
    ax.set_ylabel("Train perturbation")
    ax.set_title("Mean episode return R[train, test]")
    fig.colorbar(im, ax=ax, label="Mean episode return")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_matrix(matrix, families, ratios):
    width = max(8, max(len(family) for family in families)) + 4
    print("Mean return matrix R[train, test]:")
    print(" " * width + "".join(f"{family:>{width}}" for family in families))
    for train in families:
        print(f"{train:>{width}}" + "".join(f"{matrix[train][test]:>{width}.2f}"
                                            for test in families))
    print("\nDirected transfer ratios TR(A->B):")
    if not ratios:
        print("  (no cross-perturbation pairs in the selected families)")
    for entry in ratios:
        if entry["low_denominator"]:
            print(f"  {entry['train']}->{entry['test']}: low/negative denominator "
                  f"({entry['denominator']:.2f}); raw difference "
                  f"{entry['raw_difference']:.2f}")
        else:
            print(f"  {entry['train']}->{entry['test']}: "
                  f"{entry['transfer_ratio']:+.3f}")
    negatives = [entry for entry in ratios if entry["negative_transfer"]]
    print(f"\nNegative-transfer cells: {len(negatives)}")
    for entry in negatives:
        print(f"  {entry['train']}->{entry['test']}: cell {entry['cell_return']:.2f} "
              f"< nominal {entry['nominal_return']:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path,
                        help="Directory with eval_<family>.csv files")
    parser.add_argument("--output", type=Path, default=Path("runs/matrix-summary"))
    parser.add_argument("--families", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    args = parser.parse_args()

    eval_files = sorted(args.directory.glob("eval_*.csv"))
    if not eval_files:
        raise ValueError(f"No eval_*.csv files under {args.directory}")
    rows_by_test = {}
    for path in eval_files:
        test_family = path.stem[len("eval_"):]
        rows_by_test[test_family] = read_eval(path, test_family)

    families = args.families
    if families is None:
        families = [family for family in CANONICAL if family in rows_by_test]
    if set(families) != set(rows_by_test):
        raise ValueError("--families must match the discovered eval_*.csv files")
    if "NONE" not in families or len(set(families)) != len(families):
        raise ValueError("NONE must be present and families must be distinct")
    perturbations = [family for family in families if family != "NONE"]

    by_cell = defaultdict(list)
    for test_family, rows in rows_by_test.items():
        for row in rows:
            by_cell[(row["train_family"], int(row["train_seed"]), test_family)].append(row)

    train_families = sorted({key[0] for key in by_cell})
    if set(train_families) != set(families):
        raise ValueError("Train families must match test families for a square matrix")
    seeds = args.seeds or sorted({key[1] for key in by_cell})

    expected = None
    for (train, seed, test), rows in by_cell.items():
        eval_seeds = sorted(int(row["eval_seed"]) for row in rows)
        if expected is None:
            expected = eval_seeds
        elif eval_seeds != expected:
            raise ValueError(f"Inconsistent eval seeds in {train}-{seed}->{test}")
    if not expected:
        raise ValueError("No evaluation seeds found")

    for train in families:
        for seed in seeds:
            for test in families:
                if (train, seed, test) not in by_cell:
                    raise ValueError(f"Missing cell {train}-{seed}->{test}")

    present = {name for name in DIAGNOSTICS
               if all(name in rows[0] for rows in rows_by_test.values())}
    per_seed = {train: {test: {} for test in families} for train in families}
    for (train, seed, test), rows in by_cell.items():
        returns = [float(row["episode_return"]) for row in rows]
        if not all(math.isfinite(value) for value in returns):
            raise ValueError(f"Nonfinite return in {train}-{seed}->{test}")
        cell = {
            "mean_return": mean(returns),
            "mean_nominal_reward": mean(float(row["nominal_reward_sum"]) for row in rows),
            "fall_rate": mean(row["terminated"] == "True" for row in rows),
        }
        if "end_torso_height" in present:
            cell["mean_end_torso_height"] = mean(float(row["end_torso_height"]) for row in rows)
        if "gait_regularity" in present:
            cell["mean_gait_regularity"] = mean(float(row["gait_regularity"]) for row in rows)
        if "gait_detected" in present:
            cell["gait_detected_rate"] = mean(row["gait_detected"] == "True" for row in rows)
        per_seed[train][test][seed] = cell

    matrix = {train: {test: mean(per_seed[train][test][seed]["mean_return"]
                                 for seed in seeds)
                      for test in families} for train in families}


    ratios = []
    for train in perturbations:
        for test in perturbations:
            if train == test:
                continue
            numerator = matrix[train][test] - matrix["NONE"][test]
            denominator = matrix[test][test] - matrix["NONE"][test]
            low = denominator < 0 or abs(denominator) <= EPSILON
            ratios.append({
                "train": train, "test": test,
                "cell_return": matrix[train][test],
                "nominal_return": matrix["NONE"][test],
                "numerator": numerator, "denominator": denominator,
                "low_denominator": low,
                "transfer_ratio": None if low else numerator / denominator,
                "negative_transfer": numerator < 0,
                "raw_difference": numerator,
            })

    rng = np.random.default_rng(0)
    cell_ci = {f"{train}->{test}": bootstrap_ci(
        [per_seed[train][test][seed]["mean_return"] for seed in seeds],
        mean, rng, args.bootstrap_draws)
        for train in families for test in families}

    def ratio_stat(pairs):
        denom = mean(pair[1] for pair in pairs)
        if denom < 0 or abs(denom) <= EPSILON:
            return None
        return mean(pair[0] for pair in pairs) / denom

    ratio_ci = {}
    for entry in ratios:
        train, test = entry["train"], entry["test"]
        pairs = [(per_seed[train][test][seed]["mean_return"]
                  - per_seed["NONE"][test][seed]["mean_return"],
                  per_seed[test][test][seed]["mean_return"]
                  - per_seed["NONE"][test][seed]["mean_return"])
                 for seed in seeds]
        ratio_ci[f"{train}->{test}"] = bootstrap_ci(
            pairs, ratio_stat, rng, args.bootstrap_draws)

    summary = {
        "families": families, "train_seeds": seeds,
        "episodes_per_condition": len(expected), "eval_seeds": expected,
        "matrix": matrix, "per_seed": per_seed,
        "transfer_ratios": ratios,
        "negative_transfer": [entry for entry in ratios if entry["negative_transfer"]],
        "confidence_intervals": {"cells": cell_ci, "transfer_ratios": ratio_ci},
    }

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_heatmap(matrix, families, args.output / "heatmap.png")
    ratio_fields = ["train", "test", "cell_return", "nominal_return", "numerator",
                    "denominator", "low_denominator", "transfer_ratio",
                    "negative_transfer", "raw_difference"]
    save_csv(args.output / "transfer_ratios.csv", ratio_fields, ratios)
    save_csv(args.output / "negative_transfer.csv", ratio_fields,
             summary["negative_transfer"])
    print_matrix(matrix, families, ratios)


if __name__ == "__main__":
    main()


