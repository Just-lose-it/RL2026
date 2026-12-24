"""Evaluate frozen OBS/ACT policies on held-out physical changes."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean

from calibrate import evaluate, mean_return
from validate_physical_shifts import TRAIN_SEEDS, evaluate_checkpoint, load_policy, plot, summarize


METHODS = ("uniform", "weighted", "randomized")
TEST_SEEDS = range(62_000, 62_030)
DAMP_GRID = (0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 16)
FOLDS = (range(60_000, 60_020), range(61_000, 61_020))


def calibrate_damping(seeds):
    policy = load_policy(Path("results/reference.zip"))
    baseline = mean_return(list(evaluate(policy, "NONE", 0, seeds)))
    curve = []
    for strength in DAMP_GRID:
        score = mean_return(list(evaluate(policy, "DAMP", strength, seeds)))
        curve.append({"severity": strength, "return": score, "drop": 1 - score / baseline})
    return {"seeds": list(seeds), "baseline": baseline, "curve": curve}


def evaluate_policies(output, calibration, workers):
    previous = json.loads(Path("results/physical_shifts/summary.json").read_text())
    settings = {**previous["settings"], "DAMP": calibration["severity"]}
    tasks = [(m, seed, settings) for m in METHODS for seed in TRAIN_SEEDS]
    run = partial(evaluate_checkpoint, eval_seeds=TEST_SEEDS)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(run, tasks) for row in batch]
    results = summarize(rows, settings, METHODS)
    for method, cells in results.items():
        for metric in ("return", "retention"):
            per_seed = [[cells[f]["by_seed"][seed][metric] for f in settings if f != "NONE"]
                        for seed in TRAIN_SEEDS]
            cells["mean_" + metric] = mean(map(mean, per_seed))
            cells["worst_" + metric] = mean(map(min, per_seed))
        print(method, {f: round(cells[f]["return"], 1) for f in settings},
              "mean retention", round(cells["mean_retention"], 3), flush=True)
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"settings": settings, "train_seeds": TRAIN_SEEDS, "eval_seeds": list(TEST_SEEDS),
              "damping_calibration": calibration, "outcomes": results}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    plot(results, settings, output / "generalization.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/generalization"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--calibrate-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "damping.json"
    if path.exists():
        calibration = json.loads(path.read_text())
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            folds = list(pool.map(calibrate_damping, FOLDS))
        selected = next((a["severity"] for a, b in zip(*(f["curve"] for f in folds))
                         if min(a["drop"], b["drop"]) >= 0.2), None)
        if selected is None:
            raise ValueError("Damping grid did not reach the threshold on both folds")
        calibration = {"severity": selected, "folds": folds}
        path.write_text(json.dumps(calibration, indent=2) + "\n")
    print("Damping increase:", calibration["severity"], flush=True)
    if not args.calibrate_only:
        evaluate_policies(args.output, calibration, args.workers)


if __name__ == "__main__":
    main()
