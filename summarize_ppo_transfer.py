"""Aggregate verified, paired runs from ppo_transfer.py."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


METHODS = ("uniform", "weighted")
FAMILIES = ("NONE", "OBS", "ACT", "DYN")


def read_run(path, method, seed):
    run = json.loads((path / "run.json").read_text(encoding="utf-8"))
    if run["method"] != method or run["train_seed"] != seed:
        raise ValueError(f"Mismatched method or seed in {path}")
    if run["train_families"] != ["OBS", "ACT"] or tuple(run["test_families"]) != FAMILIES:
        raise ValueError(f"Unexpected training or evaluation families in {path}")
    expected_seeds = range(run["eval_seed"], run["eval_seed"] + run["episodes_per_condition"])
    with (path / "episodes.csv").open(newline="", encoding="utf-8") as file:
        episodes = list(csv.DictReader(file))
    if len(episodes) != len(FAMILIES) * len(expected_seeds):
        raise ValueError(f"Unexpected total episode count in {path}")
    results = {}
    for family in FAMILIES:
        rows = [row for row in episodes if row["family"] == family]
        if sorted(int(row["eval_seed"]) for row in rows) != list(expected_seeds):
            raise ValueError(f"Missing or duplicate {family} episode seeds in {path}")
        if any(float(row["severity"]) != run["severities"][family] for row in rows):
            raise ValueError(f"Mismatched evaluation strength for {family} in {path}")
        returns = [float(row["episode_return"]) for row in rows]
        if not all(map(math.isfinite, returns)):
            raise ValueError(f"Nonfinite returns for {family} in {path}")
        results[family] = {
            "mean_return": mean(returns),
            "fall_rate": mean(row["terminated"] == "True" for row in rows),
        }
    with (path / "weights.csv").open(newline="", encoding="utf-8") as file:
        weight_rows = list(csv.DictReader(file))
    if [int(row["timesteps"]) for row in weight_rows] != list(range(1000, run["steps"] + 1, 1000)):
        raise ValueError(f"Training weights are missing updates in {path}")
    for row in weight_rows:
        obs, act = float(row["obs_weight"]), float(row["act_weight"])
        if not (0 < obs < 1 and 0 < act < 1 and math.isclose(obs + act, 1.0)):
            raise ValueError(f"Invalid training weights in {path}")
        if method == "uniform" and obs != 0.5:
            raise ValueError(f"Uniform condition has a non-uniform weight in {path}")
        if method == "weighted" and row["obs_recent_return"] and row["act_recent_return"]:
            delta = float(row["obs_recent_return"]) - float(row["act_recent_return"])
            expected = (1 - run["uniform_weight_share"]) / (1 + math.exp(delta / run["temperature"]))
            expected += run["uniform_weight_share"] / 2
            if not math.isclose(obs, expected):
                raise ValueError(f"Weighted condition does not match its weighting rule in {path}")
    metrics = {family: result["mean_return"] for family, result in results.items()}
    metrics["worst_seen"] = min(metrics["OBS"], metrics["ACT"])
    return run, {"evaluation": results, "metrics": metrics,
                 "mean_obs_weight": mean(float(row["obs_weight"]) for row in weight_rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Training seeds must be distinct")
    protocol = None
    pairs = []
    for seed in args.seeds:
        pair = {"train_seed": seed}
        for method in METHODS:
            run, result = read_run(args.directory / f"{method}-{seed}", method, seed)
            common = {key: value for key, value in run.items() if key not in ("method", "train_seed")}
            if protocol is None:
                protocol = common
            elif common != protocol:
                raise ValueError(f"Inconsistent protocol for {method} seed {seed}")
            pair[method] = result
        pair["weighted_minus_uniform"] = {
            metric: pair["weighted"]["metrics"][metric] - pair["uniform"]["metrics"][metric]
            for metric in pair["uniform"]["metrics"]
        }
        pairs.append(pair)

    metrics = pairs[0]["weighted_minus_uniform"]
    method_means = {
        method: {metric: mean(pair[method]["metrics"][metric] for pair in pairs) for metric in metrics}
        for method in METHODS
    }
    deltas = {metric: mean(pair["weighted_minus_uniform"][metric] for pair in pairs)
              for metric in metrics}
    report = {"protocol": protocol, "pairs": pairs, "mean_returns": method_means,
              "mean_paired_difference": deltas}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(report, indent=2) + "\n")
    for metric, delta in deltas.items():
        print(f"{metric:10} {method_means['uniform'][metric]:8.2f} -> "
              f"{method_means['weighted'][metric]:8.2f} ({delta:+.2f})")


if __name__ == "__main__":
    main()
