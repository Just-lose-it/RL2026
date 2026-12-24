"""Matched tests of short history, masked history, and nominal training data."""

import argparse
import csv
import json
from statistics import mean
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

from evaluate_consistency import CONDITIONS, OUT as ARCHIVE, SEEDS, load_checkpoint, summarize_results
from evaluate_persistent_act import ScheduledPush, SHIFTS, schedule
from hopper_env import make_env
from train_context import ROOT, SEVERITIES, WithHistory, config
from validate_physical_shifts import TRAIN_SEEDS, load_policy


METHODS = ("weighted", "history", "mix", "masked")
OUT = Path("results/context")


def checkpoint(method, seed):
    training = "history" if method == "masked" else method
    directory = ROOT / f"{training}-{seed}"
    expected = config(training, seed)
    if json.loads((directory / "run.json").read_text()) != expected:
        raise ValueError(f"Unmatched settings in {directory}")
    model = load_policy(directory / "policy.zip")
    assert model.num_timesteps == expected["steps"] and model.seed == seed
    assert model.context_method == training and model.method == "weighted"
    assert model.n_steps == expected["samples_per_env"] and model.n_envs == len(expected["layout"])
    assert getattr(model, "clean_mix", False) == (training == "mix")
    with (directory / "weights.csv").open(newline="") as file:
        weights = list(csv.DictReader(file))
    assert len(weights) == 1000
    for i, w in enumerate(weights, 1):
        assert int(w["timesteps"]) == i * 1000
        clean = float(w.get("clean_weight", 0))
        assert clean == (0.2 if training == "mix" else 0)
        assert abs(float(w["obs_weight"]) + float(w["act_weight"]) + clean - 1) < 1e-6
    return model


def episodes(model, method, family, severity, seeds):
    raw = ScheduledPush() if family == "RANDOM_PUSH" else make_env(family, severity)
    env = WithHistory(raw, mask=method == "masked") if method in ("masked", "history") else raw
    with closing(env):
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            total = 0.0
            for n in range(1, 1001):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, term, trunc, _ = env.step(action)
                total += reward
                if term or trunc:
                    break
            assert term or trunc
            pushes = []
            if family == "RANDOM_PUSH":
                pushes = raw.applied
                assert pushes == [t for t in schedule(seed) if t <= n]
            elif family == "PUSH":
                pushes = list(range(50, n+1, 100))
            yield {"family": family, "severity": severity, "eval_seed": seed,
                   "episode_return": float(total), "nominal_reward_sum": float(total),
                   "steps": n, "terminated": term, "truncated": trunc,
                   "applied_pushes": " ".join(map(str, pushes))}


def evaluate_task(task):
    method, seed = task
    model = checkpoint(method, seed)
    rows = [{"method": method, "train_seed": seed, **row}
            for family, severity in CONDITIONS.items()
            for row in episodes(model, method, family, severity, SEEDS)]
    print(f"{method}-{seed} {len(rows)} episodes", flush=True)
    return rows


def source_task(task):
    method, seed = task
    model = load_checkpoint(method, seed) if method == "weighted" else checkpoint(method, seed)
    return [{"method": method, "train_seed": seed, **row}
            for f in ("NONE", "OBS", "ACT", "DYN")
            for row in episodes(model, method, f, SEVERITIES[f], range(30000, 30020))]


def source_check(workers):
    tasks = [(m, s) for m in METHODS[:3] for s in TRAIN_SEEDS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(source_task, tasks) for r in batch]
    assert len(rows) == 720
    for seed in TRAIN_SEEDS:
        with Path(f"runs/ppo-transfer/weighted-{seed}/episodes.csv").open(newline="") as file:
            saved = {(r["family"], int(r["eval_seed"])): float(r["episode_return"])
                     for r in csv.DictReader(file)}
        for r in rows:
            if r["method"] == "weighted" and r["train_seed"] == seed:
                assert saved[r["family"], r["eval_seed"]] == r["episode_return"]
    for method in METHODS[:3]:
        print(method, {f: round(mean(r["episode_return"] for r in rows
                                      if r["method"] == method and r["family"] == f), 1)
                       for f in SEVERITIES})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "source_check.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def archived_baseline():
    report = json.loads((ARCHIVE / "summary.json").read_text())
    assert report["settings"] == CONDITIONS and report["eval_seeds"] == list(SEEDS)
    assert report["train_seeds"] == list(TRAIN_SEEDS) and report["mean_over"] == list(SHIFTS)
    with (ARCHIVE / "episodes.csv").open(newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["method"] == "weighted"]
    for row in rows:
        for k in ("steps", "train_seed", "eval_seed"):
            row[k] = int(row[k])
        for k in ("episode_return", "nominal_reward_sum", "severity"):
            row[k] = float(row[k])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--source-check", action="store_true", help="Repeat the original four-condition test")
    args = parser.parse_args()
    if args.source_check:
        return source_check(args.workers)
    rows = archived_baseline()
    tasks = [(method, seed) for method in METHODS[1:] for seed in TRAIN_SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(evaluate_task, tasks):
            rows.extend(batch)
    extra = {}
    for method in METHODS:
        for seed in TRAIN_SEEDS:
            clean = [r for r in rows if r["method"] == method and r["train_seed"] == seed
                     and r["family"] == "NONE"]
            extra[method, seed] = {"complete": sum(r["steps"] == 1000 for r in clean)/len(clean)}
    results = summarize_results(rows, extra, METHODS)
    archived = json.loads((ARCHIVE / "summary.json").read_text())["outcomes"]["weighted"]
    for f in CONDITIONS:
        np.testing.assert_allclose(results["weighted"][f]["return"], archived[f]["return"])
    report = {"outcomes": results, "settings": CONDITIONS, "mean_over": SHIFTS,
              "eval_seeds": list(SEEDS), "train_seeds": TRAIN_SEEDS, "archived": ["weighted"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    with (OUT / "episodes.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (OUT / "by_seed.csv").open("w", newline="") as file:
        rows = [{"method": m, "seed": s, **{f: values[f]["by_seed"][s]["return"] for f in CONDITIONS},
                 **values["metrics"]["by_seed"][s]} for m, values in results.items() for s in TRAIN_SEEDS]
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
