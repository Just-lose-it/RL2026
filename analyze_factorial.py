"""Audit saved trials and summarize paired 2x2 effects at the training-seed level."""

import argparse
import csv
import json
import math
from collections import defaultdict
from statistics import mean, stdev

from evaluate_factorial import (ARMS, CHECKPOINTS, CONDITIONS, FINAL, FOLLOWUP, OUT, RUNS,
                               SCORE_WEIGHTS, SEEDS, SHIFTS, TEST, VALID, schedule, write_csv)


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def verify_training():
    for arm in ARMS:
        for seed in SEEDS:
            folder = RUNS / f"{arm}-{seed}"
            weights = read(folder / "weights.csv")
            assert len(weights) == 1000
            assert all((folder / f"{s}.zip").exists() for s in CHECKPOINTS)
            clean = .2 if arm in ("C", "D") else 0.
            for i, row in enumerate(weights, 1):
                assert int(row["timesteps"]) == i*1000
                q = .5
                if arm in ("B", "D") and row["obs_recent_return"] and row["act_recent_return"]:
                    gap = float(row["obs_recent_return"]) - float(row["act_recent_return"])
                    q = .1 + .8 / (1 + math.exp(gap / 1000))
                target = ((1-clean)*q, (1-clean)*(1-q), clean)
                for name, expected in zip(("obs_weight", "act_weight", "clean_weight"), target):
                    assert math.isclose(float(row[name]), expected, abs_tol=1e-7)


def group_trials(name, seeds, conditions):
    groups = defaultdict(list)
    for r in read(OUT / name):
        key = (r["arm"], int(r["seed"]), int(r["step"]), r["family"])
        assert key[3] in conditions
        assert math.isfinite(float(r["episode_return"])) and 1 <= int(r["steps"]) <= 1000
        assert int(r["completed"]) == (int(r["steps"]) == 1000 and int(r["terminated"]) == 0)
        groups[key].append(r)
    for batch in groups.values():
        assert sorted(int(r["eval_seed"]) for r in batch) == list(seeds)
    return groups


def verify_selection():
    groups = group_trials("validation.csv", VALID, SCORE_WEIGHTS)
    assert len(groups) == len(ARMS)*len(SEEDS)*len(CHECKPOINTS)*3
    selected = json.loads((OUT / "selected.json").read_text())
    trace = read(OUT / "candidates.csv")
    assert len(trace) == 240 and len(selected) == 12
    for choice in selected:
        arm, seed = choice["arm"], choice["seed"]
        ranking = []
        for step in CHECKPOINTS:
            cells = {f: groups[arm, seed, step, f] for f in SCORE_WEIGHTS}
            score = sum(w*mean(float(r["episode_return"]) for r in cells[f])
                        for f, w in SCORE_WEIGHTS.items())
            complete = sum(int(r["completed"]) for r in cells["NONE"])
            ranking.append((min(18, complete), score, -step))
        n, score, negstep = max(ranking)
        assert choice["step"] == -negstep and math.isclose(score, choice["score"])
        assert choice["eligible"] == int(n == 18)
    return {(r["arm"], r["seed"]): r["step"] for r in selected}


def verify_test(steps):
    groups = group_trials("episodes.csv", TEST, CONDITIONS)
    raw = read(OUT / "by_seed.csv")
    assert len(raw) == len(ARMS)*len(SEEDS)*2
    assert len(groups) == sum(len({s, FINAL}) for s in steps.values())*len(CONDITIONS)
    data = {}
    for r in raw:
        arm, seed, mode = r["arm"], int(r["seed"]), r["mode"]
        step = int(r["step"])
        assert step == (FINAL if mode == "final" else steps[arm, seed])
        scores = {f: mean(float(row["episode_return"]) for row in groups[arm, seed, step, f])
                  for f in CONDITIONS}
        scores["unseen"] = mean(scores[f] for f in SHIFTS)
        scores["retention"] = scores["unseen"]/scores["NONE"]
        clean = groups[arm, seed, step, "NONE"]
        scores["clean_success"] = mean(int(x["completed"]) for x in clean)
        scores["clean_length"] = mean(int(x["steps"]) for x in clean)
        pushes = groups[arm, seed, step, "RANDOM_PUSH"]
        scores["survival"] = mean(int(x["steps"]) > schedule(int(x["eval_seed"]))[1] + FOLLOWUP
                                  for x in pushes)
        for key, value in scores.items():
            assert math.isclose(value, float(r[key]), abs_tol=1e-8)
        data[mode, arm, seed] = scores
    print("Verified 240 candidates, 14,400 validation and",
          sum(map(len, groups.values())), "unique test episodes")
    return data


def effect(mode, name, metric, diffs):
    # Two-sided 95% Student-t interval with 3 independent paired training runs (df=2).
    assert len(diffs) == 3
    margin = 4.30265273 * stdev(diffs) / math.sqrt(3)
    return dict(mode=mode, contrast=name, metric=metric,
                **{f"seed_{s}": d for s, d in zip(SEEDS, diffs)},
                mean=mean(diffs), sd=stdev(diffs), low=mean(diffs)-margin, high=mean(diffs)+margin)


def summarize(data):
    rows, effects = [], []
    metrics = list(data["final", "A", SEEDS[0]])
    contrasts = {"B-A": (-1,1,0,0), "D-C": (0,0,-1,1), "C-A": (-1,0,1,0),
                 "D-B": (0,-1,0,1), "D-A": (-1,0,0,1),
                 "clean": (-.5,-.5,.5,.5), "weighting": (-.5,.5,-.5,.5),
                 "interaction": (1,-1,-1,1)}
    for mode in ("final", "selected"):
        for arm in ARMS:
            runs = [data[mode, arm, s] for s in SEEDS]
            scores = [r["unseen"] for r in runs]
            rows.append(dict(mode=mode, arm=arm, **{m: mean(r[m] for r in runs) for m in metrics},
                             unseen_sd=stdev(scores), unseen_min=min(scores),
                             clean_sd=stdev(r["NONE"] for r in runs)))
            print(mode, arm, "clean, unseen, sd, worst, retention, success",
                  [round(rows[-1][m], 3) for m in ("NONE","unseen","unseen_sd","unseen_min",
                                                 "retention","clean_success")])
        for name, coeff in contrasts.items():
            for metric in metrics:
                values = [sum(c*data[mode,a,s][metric] for a,c in zip(ARMS,coeff)) for s in SEEDS]
                effects.append(effect(mode, name, metric, values))
    # Average paired changes within seed before calculating uncertainty across seeds.
    changes = {}
    for a in ARMS:
        for s in SEEDS:
            x, y = data["final", a, s], data["selected", a, s]
            d = {m: y[m]-x[m] for m in metrics}
            d["base_term"] = d["NONE"] * (x["retention"] + y["retention"]) / 2
            d["retention_term"] = d["retention"] * (x["NONE"] + y["NONE"]) / 2
            assert math.isclose(d["base_term"] + d["retention_term"], d["unseen"], abs_tol=1e-8)
            changes[a,s] = d
    for label in (*ARMS, "all"):
        arms = ARMS if label == "all" else [label]
        for metric in (*metrics, "base_term", "retention_term"):
            values = [mean(changes[a,s][metric] for a in arms) for s in SEEDS]
            effects.append(effect("selected-final", label, metric, values))
    write_csv(OUT / "summary.csv", rows)
    write_csv(OUT / "effects.csv", effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-only", action="store_true", help="Skip local training logs and checkpoints")
    args = parser.parse_args()
    assert set(TEST).isdisjoint(VALID)
    if not args.results_only:
        verify_training()
        print("Verified 12,000 training log entries and presence of 240 checkpoints")
    summarize(verify_test(verify_selection()))
