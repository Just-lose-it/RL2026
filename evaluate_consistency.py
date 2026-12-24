"""Paired evaluation of weighted PPO with and without observation consistency."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from calibrate import evaluate
from evaluate_persistent_act import FOLLOWUP, SETTINGS, SHIFTS, push_trials, schedule
from hopper_env import make_env
from ppo_transfer import OBS_JITTER
from validate_physical_shifts import TRAIN_SEEDS, load_policy, summarize


METHODS = ("uniform", "weighted", "kl0.005", "kl0.05")
MEAN_METHODS = ("mean0.025", "mean0.25")
RAMP_METHODS = ("mean0.037625", "ramp")
RAMP_CONTROLS = ("weighted", "mean0.25")
SEEDS = range(64_000, 64_060)
PROBE_SEEDS = range(65_000, 65_020)
CONDITIONS = {**SETTINGS, "UPHILL": 3, "DOWNHILL": 3, "RANDOM_PUSH": SETTINGS["PUSH"]}
OUT = Path("results/consistency")
MEAN_OUT = Path("results/mean_consistency")
RAMP_OUT = Path("results/delayed_consistency")


def shared_probes():
    """Collect a single set of observations independent of the policies being compared."""
    reference = load_policy(Path("results/reference.zip"))
    states = []
    for family in ("NONE", "PUSH"):
        with closing(make_env(family, SETTINGS[family])) as env:
            for seed in PROBE_SEEDS:
                obs, _ = env.reset(seed=seed)
                for i in range(250):
                    if i % 5 == 0:
                        states.append(obs.copy())
                    obs, _, done, timeout, _ = env.step(reference.predict(obs, deterministic=True)[0])
                    if done or timeout:
                        break
    obs = np.asarray(states, dtype=np.float32)
    rng = np.random.default_rng(66_000)
    return obs, rng.normal(0, OBS_JITTER, obs.shape).astype(np.float32)


@torch.no_grad()
def sensitivity(model, probes):
    obs, delta = map(torch.from_numpy, probes)
    policy = model.policy
    mu = policy.get_distribution(obs).distribution.mean
    perturbed = policy.get_distribution(obs + delta).distribution.mean
    sigma = policy.log_std.exp()
    # Both distributions have the same diagonal covariance for any given policy.
    kl = 0.5 * ((mu - perturbed) / sigma).square().sum(-1)
    diff = mu.clamp(-1, 1) - perturbed.clamp(-1, 1)
    return {"kl": kl.mean().item(), "action_change": diff.norm(dim=-1).mean().item(),
            "mean_square": (mu - perturbed).square().sum(-1).mean().item(),
            "mean_change": (mu - perturbed).norm(dim=-1).mean().item(),
            "policy_std": sigma.mean().item()}


def load_checkpoint(method, seed):
    baseline = Path("runs/ppo-transfer")
    directory = baseline / f"{method}-{seed}"
    config = json.loads((baseline / f"weighted-{seed}/run.json").read_text())
    if method == "ramp":
        directory = Path("runs/consistency") / f"{method}-{seed}"
        config["consistency"] = {"lambda": 0.25, "jitter_std": OBS_JITTER,
                                 "penalty": "mean", "ramp_start": 700_000}
    elif method.startswith(("kl", "mean")):
        directory = Path("runs/consistency") / f"{method}-{seed}"
        penalty = "mean" if method.startswith("mean") else "kl"
        config["consistency"] = {"lambda": float(method[len(penalty):]), "jitter_std": OBS_JITTER}
        if penalty == "mean":
            config["consistency"]["penalty"] = penalty
    else:
        config["method"] = method
    if config != json.loads((directory / "run.json").read_text()):
        raise ValueError(f"Unmatched run settings: {directory}")
    model = load_policy(directory / "policy.zip")
    if model.num_timesteps != 1_000_000 or model.seed != seed:
        raise ValueError(f"Unexpected checkpoint: {directory}")
    if method.startswith("mean") or method == "ramp":
        settings = config["consistency"]
        if (getattr(model, "penalty_kind", None) != "mean" or model.consistency != settings["lambda"]
                or getattr(model, "ramp_start", None) != settings.get("ramp_start")):
            raise ValueError(f"Incorrect penalty: {directory}")
    return model


def test_model(task):
    method, seed, probes = task
    model = load_checkpoint(method, seed)
    metrics = sensitivity(model, probes)
    rows = []
    for family, severity in CONDITIONS.items():
        if family == "RANDOM_PUSH":
            trials = push_trials(model, SEEDS, (family,))
        else:
            trials = evaluate(model, family, severity, SEEDS)
        for row in trials:
            row.update(method=method, train_seed=seed)
            row.setdefault("applied_pushes", "")
            if family == "PUSH":
                row["applied_pushes"] = " ".join(map(str, range(50, row["steps"]+1, 100)))
            rows.append(row)
    print(method, seed, len(rows), "episodes", flush=True)
    return rows, metrics


def summarize_results(rows, probes, methods=METHODS):
    outcomes = summarize(rows, CONDITIONS, methods)
    for method, cells in outcomes.items():
        per_seed = {}
        for seed in TRAIN_SEEDS:
            selected = [r for r in rows if r["method"] == method and r["train_seed"] == seed]
            for family in CONDITIONS:
                assert sorted(r["eval_seed"] for r in selected if r["family"] == family) == list(SEEDS)
            two_push = sum(r["steps"] > schedule(r["eval_seed"])[1] + FOLLOWUP
                           for r in selected if r["family"] == "RANDOM_PUSH")
            per_seed[seed] = {
                **probes[method, seed],
                "unseen": mean(cells[f]["by_seed"][seed]["return"] for f in SHIFTS),
                "retention": mean(cells[f]["by_seed"][seed]["retention"] for f in SHIFTS),
                "slope": mean(cells[f]["by_seed"][seed]["return"] for f in ("UPHILL", "DOWNHILL")),
                "survival": two_push / len(SEEDS),
            }
        cells["metrics"] = {key: mean(v[key] for v in per_seed.values())
                            for key in per_seed[TRAIN_SEEDS[0]]}
        cells["metrics"]["by_seed"] = per_seed
        print(method, {k: round(cells[k]["return"]) for k in CONDITIONS},
              {k: round(v, 4) for k, v in cells["metrics"].items() if k != "by_seed"})
    return outcomes


def read_controls(probes, folder=OUT, methods=METHODS):
    """Reuse matched episode returns and recompute all sensitivity metrics."""
    previous = json.loads((folder / "summary.json").read_text())
    expected = dict(settings=CONDITIONS, eval_seeds=list(SEEDS), train_seeds=list(TRAIN_SEEDS),
                    probe_seeds=list(PROBE_SEEDS), probe_size=len(probes[0]),
                    jitter_std=OBS_JITTER, mean_over=list(SHIFTS))
    if any(previous[k] != v for k, v in expected.items()):
        raise ValueError("Previous evaluation used a different protocol")
    with (folder / "episodes.csv").open(encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["method"] in methods]
    for row in rows:
        for key in ("steps", "train_seed", "eval_seed"):
            row[key] = int(row[key])
        for key in ("episode_return", "nominal_reward_sum", "severity"):
            row[key] = float(row[key])
    metrics = {}
    for method in methods:
        for seed in TRAIN_SEEDS:
            current = sensitivity(load_checkpoint(method, seed), probes)
            recorded = previous["outcomes"][method]["metrics"]["by_seed"][str(seed)]
            for key in ("kl", "action_change", "mean_change", "policy_std"):
                np.testing.assert_allclose(current[key], recorded[key], rtol=1e-5)
            metrics[method, seed] = current
    return rows, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    experiments = parser.add_mutually_exclusive_group()
    experiments.add_argument("--compare-mean", action="store_true",
                        help="Evaluate both mean penalties against the saved paired controls")
    experiments.add_argument("--compare-ramp", action="store_true",
                             help="Evaluate delayed and equal-sum penalties with archived controls")
    args = parser.parse_args()
    if args.compare_ramp:
        new_methods, controls, archive, destination = RAMP_METHODS, RAMP_CONTROLS, MEAN_OUT, RAMP_OUT
    elif args.compare_mean:
        new_methods, controls, archive, destination = MEAN_METHODS, METHODS, OUT, MEAN_OUT
    else:
        new_methods, controls, archive, destination = METHODS, (), None, OUT
    args.output = args.output or destination
    if controls and args.output.resolve() == archive.resolve():
        parser.error("Choose an output directory separate from the controls")
    probes = shared_probes()
    methods = controls + new_methods
    tasks = [(m, s, probes) for m in new_methods for s in TRAIN_SEEDS]
    rows, sensitivity_by_run = read_controls(probes, archive, controls) if controls else ([], {})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for (m, s, _), (episodes, metrics) in zip(tasks, pool.map(test_model, tasks)):
            rows.extend(episodes)
            sensitivity_by_run[m, s] = metrics
    results = summarize_results(rows, sensitivity_by_run, methods)
    report = {"settings": CONDITIONS, "eval_seeds": list(SEEDS), "train_seeds": TRAIN_SEEDS,
              "probe_seeds": list(PROBE_SEEDS), "probe_size": len(probes[0]),
              "jitter_std": OBS_JITTER, "mean_over": SHIFTS, "outcomes": results,
              "reevaluated_methods": new_methods}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
