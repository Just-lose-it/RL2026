"""Compare two frozen weighted PPO variants on shared, unseen physical shifts."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path
from statistics import mean

import numpy as np

from calibrate import evaluate
from hopper_env import PerturbedHopper
from ppo_transfer import HOLD_CHANCE, HOLD_LENGTH
from validate_physical_shifts import TRAIN_SEEDS, load_policy, summarize


ROOTS = {"uniform": Path("runs/ppo-transfer"), "iid": Path("runs/ppo-transfer"),
         "persistent": Path("runs/persistent-act")}
EVAL_SEEDS = range(63_000, 63_060)
FIRST = (30, 70)
GAP = (70, 130)
FOLLOWUP = 60
SHIFTS = ("FRIC", "MASS", "DAMP", "RANDOM_PUSH")
TIMING_CHECKS = ("RANDOM_FIRST", "RANDOM_GAPS")
SETTINGS = json.loads(Path("results/generalization/summary.json").read_text())["settings"]


def schedule(seed, family="RANDOM_PUSH"):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3]))
    first = int(rng.integers(FIRST[0], FIRST[1] + 1))
    steps = [50 if family == "RANDOM_GAPS" else first]
    while True:
        gap = int(rng.integers(GAP[0], GAP[1] + 1))
        step = steps[-1] + (100 if family == "RANDOM_FIRST" else gap)
        if step > 1000:
            return tuple(steps)
        steps.append(step)


class ScheduledPush(PerturbedHopper):
    def __init__(self):
        super().__init__("PUSH", SETTINGS["PUSH"])

    def reset(self, *, seed, options=None):
        self.events = schedule(seed)
        self.applied = []
        return super().reset(seed=seed, options=options)

    def _push_due(self):
        if self._step_index in self.events:
            self.applied.append(self._step_index)
            return True
        return False


def push_trials(policy, seeds, families):
    with closing(ScheduledPush()) as env:
        for seed in seeds:
            for family in families:
                obs, _ = env.reset(seed=seed)
                env.events = schedule(seed, family)
                if family == "SINGLE_PUSH":
                    env.events = env.events[:1]
                total = 0.0
                for step in range(1, 1001):
                    action, _ = policy.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, _ = env.step(action)
                    total += reward
                    if terminated or truncated:
                        break
                assert env.applied == [t for t in env.events if t <= step]
                yield {
                    "family": family, "severity": env.severity, "eval_seed": seed,
                    "episode_return": float(total), "nominal_reward_sum": float(total),
                    "steps": step, "terminated": terminated, "truncated": truncated,
                    "applied_pushes": " ".join(map(str, env.applied)),
                }


def checkpoint(method, seed):
    training = "uniform" if method == "uniform" else "weighted"
    directory = ROOTS[method] / f"{training}-{seed}"
    config = json.loads((directory / "run.json").read_text())
    expected = json.loads((ROOTS["iid"] / f"weighted-{seed}/run.json").read_text())
    if method == "persistent":
        expected["persistent_act"] = {"block_probability": HOLD_CHANCE, "block_length": HOLD_LENGTH}
    expected["method"] = training
    if config != expected or config["train_seed"] != seed:
        raise ValueError(f"Unexpected training configuration in {directory}")
    policy = load_policy(directory / "policy.zip")
    if policy.num_timesteps != 1_000_000 or policy.seed != seed:
        raise ValueError(f"Unexpected checkpoint in {directory}")
    return policy


def evaluate_model(task):
    method, seed = task
    policy = checkpoint(method, seed)
    rows = []
    for family, severity in SETTINGS.items():
        rows.extend(evaluate(policy, family, severity, EVAL_SEEDS))
    rows.extend(push_trials(policy, EVAL_SEEDS, ("SINGLE_PUSH", "RANDOM_PUSH", *TIMING_CHECKS)))
    for row in rows:
        row.update(method=method, train_seed=seed)
        n = row["steps"]
        if row["family"] == "PUSH":
            row["applied_pushes"] = " ".join(map(str, range(50, n + 1, 100)))
        row.setdefault("applied_pushes", "")
        # The single-push and clean controls use the same hypothetical second time.
        if row["family"] in ("NONE", "SINGLE_PUSH", "RANDOM_PUSH"):
            first, second = schedule(row["eval_seed"])[:2]
            row.update(first_time=first, second_time=second, reached_second=int(n >= second),
                       survived_followup=int(n > second + FOLLOWUP))
    print(f"{method}-{seed}: {len(rows)} episodes", flush=True)
    return rows


def summarize_trials(rows):
    settings = {**SETTINGS, **{f: SETTINGS["PUSH"]
                              for f in ("SINGLE_PUSH", "RANDOM_PUSH", *TIMING_CHECKS)}}
    outcomes = summarize(rows, settings, ROOTS)
    for method, cells in outcomes.items():
        for metric in ("return", "retention"):
            cells["mean_" + metric] = mean(cells[f][metric] for f in SHIFTS)
        for family in ("NONE", "SINGLE_PUSH", "RANDOM_PUSH"):
            for seed in TRAIN_SEEDS:
                group = [r for r in rows if r["method"] == method and r["family"] == family
                         and r["train_seed"] == seed]
                assert sorted(r["eval_seed"] for r in group) == list(EVAL_SEEDS)
                for key in ("reached_second", "survived_followup"):
                    cells[family]["by_seed"][seed][key] = sum(r[key] for r in group)
            for key in ("reached_second", "survived_followup"):
                cells[family][key] = sum(v[key] for v in cells[family]["by_seed"].values())
    return {"train_seeds": TRAIN_SEEDS, "eval_seeds": list(EVAL_SEEDS), "settings": settings,
            "first_range": FIRST, "gap_range": GAP, "followup": FOLLOWUP,
            "mean_over": SHIFTS, "outcomes": outcomes}


def save_results(rows, output):
    report = summarize_trials(rows)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    for method, cells in report["outcomes"].items():
        print(method, {k: round(cells[k]["return"]) for k in report["settings"]},
              "survived", cells["RANDOM_PUSH"]["survived_followup"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("results/persistent_act"))
    args = parser.parse_args()
    tasks = [(m, s) for m in ROOTS for s in TRAIN_SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for batch in pool.map(evaluate_model, tasks) for row in batch]
    save_results(rows, args.output)


if __name__ == "__main__":
    main()
