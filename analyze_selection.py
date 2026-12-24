"""Audit selection from validation only. Compare paired policies on two test batches."""

import math
from statistics import mean, stdev

from analyze_factorial import effect, group_trials, read
from evaluate_factorial import (ARMS, CONDITIONS, FOLLOWUP, SEEDS, SHIFTS, TEST,
                                schedule, write_csv)
from evaluate_selection import BASE, FRESH, OUT, RULES, key, select


def verify_picks():
    picks = read(OUT / "picks.csv")
    assert picks == [{k: str(v) for k, v in p.items()} for p in select()]
    trace = read(BASE / "candidates.csv")
    for p in picks:
        arm, seed, step = key(p)
        rows = [r for r in trace if key(r)[:2] == (arm,seed)]
        assert len(rows) == 20
        def rank(r):
            score = float(r["score"])
            return ({"final": int(r["step"]), "clean": float(r["NONE"]),
                     "noise": float(r["OBS"])+float(r["ACT"]), "average": score,
                     "constrained": (min(18, int(r["completed"])), score)}[p["rule"]],
                    -int(r["step"]))
        assert int(max(rows, key=rank)["step"]) == step
    return picks


def measure(groups, model):
    cells = {f: groups[(*model,f)] for f in CONDITIONS}
    scores = {f: mean(float(r["episode_return"]) for r in rows) for f,rows in cells.items()}
    unseen = mean(scores[f] for f in SHIFTS)
    return dict(**scores, unseen=unseen, retention=unseen/scores["NONE"],
                clean_success=mean(int(r["completed"]) for r in cells["NONE"]),
                survival=mean(int(r["steps"]) > schedule(int(r["eval_seed"]))[1]+FOLLOWUP
                              for r in cells["RANDOM_PUSH"]))


def evaluate_saved(picks, batch):
    models = set(map(key, picks))
    if batch == "original":
        groups = group_trials("episodes.csv", TEST, CONDITIONS)
        extra = group_trials((OUT / "extra.csv").resolve(), TEST, CONDITIONS)
        assert groups.keys().isdisjoint(extra.keys())
        groups.update(extra)
    else:
        groups = group_trials((OUT / "fresh.csv").resolve(), FRESH, CONDITIONS)
    assert set(groups) == {(*m, f) for m in models for f in CONDITIONS}
    print(batch, len(models), "models,", sum(map(len,groups.values())), "episodes")
    scores = {m: measure(groups,m) for m in models}
    if batch == "original":
        for r in read(BASE / "by_seed.csv"):
            for metric, value in scores[key(r)].items():
                assert math.isclose(value,float(r[metric]),abs_tol=1e-8)
    return scores


def summarize(picks, batch, scores):
    steps = {(p["rule"], p["arm"], int(p["seed"])): int(p["step"]) for p in picks}
    values = {(r,a,s): scores[a,s,t] for (r,a,s),t in steps.items()}
    metrics = list(next(iter(values.values())))
    detail, summary, effects = [], [], []
    for rule in RULES:
        for a in ARMS:
            for s in SEEDS:
                k = rule,a,s
                detail.append(dict(batch=batch, rule=rule, arm=a, seed=s, step=steps[k],
                                   **values[k], delta_final=values[k]["unseen"]-values["final",a,s]["unseen"],
                                   delta_average=values[k]["unseen"]-values["average",a,s]["unseen"]))
        for label in ("all", *ARMS):
            arms = ARMS if label == "all" else [label]
            keys = [(rule,a,s) for a in arms for s in SEEDS]
            by_seed = [mean(values[rule,a,s]["unseen"] for a in arms) for s in SEEDS]
            summary.append(dict(batch=batch, rule=rule, arm=label,
                                **{m: mean(values[k][m] for k in keys) for m in metrics},
                                seed_sd=stdev(by_seed), worst_run=min(values[k]["unseen"] for k in keys)))
    for i,rule in enumerate(RULES):
        for ref in RULES[:i]:
            pairs = [(a,s) for a in ARMS for s in SEEDS]
            changed = sum(steps[rule,a,s] != steps[ref,a,s] for a,s in pairs)
            for metric in metrics:
                d = {(a,s): values[rule,a,s][metric]-values[ref,a,s][metric] for a,s in pairs}
                diffs = [mean(d[a,s] for a in ARMS) for s in SEEDS]
                effects.append(dict(**effect(batch, f"{rule}-{ref}", metric, diffs),
                                    changed=changed, wins=sum(v>0 for v in d.values()),
                                    ties=sum(v==0 for v in d.values()), losses=sum(v<0 for v in d.values())))
    return detail, summary, effects


if __name__ == "__main__":
    picks = verify_picks()
    tables = [summarize(picks,b,evaluate_saved(picks,b)) for b in ("original","fresh")]
    for i, name in enumerate(("by_seed", "summary", "effects")):
        write_csv(OUT / f"{name}.csv", tables[0][i] + tables[1][i])
