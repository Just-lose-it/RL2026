"""Freeze five source-only selection rules, fill gaps and replicate on fresh reset seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
from statistics import mean

from analyze_factorial import group_trials, read, verify_selection
from evaluate_factorial import (ARMS, CHECKPOINTS, CONDITIONS, OUT as BASE,
                                SCORE_WEIGHTS, SEEDS, TEST, VALID, choose, load,
                                make_batch, rollout, write_csv)


OUT = Path("results/selection")
FRESH = range(72_000, 72_060)
RULES = ("final", "clean", "noise", "average", "constrained")


def select():
    """Compute every choice from validation episodes before reading test files."""
    original = verify_selection()
    groups = group_trials("validation.csv", VALID, SCORE_WEIGHTS)
    picks = []
    for arm in ARMS:
        for seed in SEEDS:
            candidates = []
            for step in CHECKPOINTS:
                cells = {f: groups[arm, seed, step, f] for f in SCORE_WEIGHTS}
                values = {f: mean(float(r["episode_return"]) for r in rows)
                          for f, rows in cells.items()}
                completed = sum(int(r["completed"]) for r in cells["NONE"])
                candidates.append(dict(step=step, **values, completed=completed,
                                       eligible=int(completed >= 18),
                                       noise=(values["OBS"] + values["ACT"])/2,
                                       score=sum(w*values[f] for f,w in SCORE_WEIGHTS.items())))
            for rule, metric in zip(RULES, ("step", "NONE", "noise", "score", None)):
                if rule == "constrained":
                    winner = choose(candidates)
                    assert winner["step"] == original[arm,seed]
                else:
                    winner = max(candidates, key=lambda c: (c[metric], -c["step"]))
                picks.append(dict(arm=arm, seed=seed, rule=rule, **winner))
    return picks


def key(row):
    return row["arm"], int(row["seed"]), int(row["step"])


def evaluate(task):
    batch, (arm, seed, step) = task
    model = load(arm, seed, step)
    seeds = TEST if batch == "extra" else FRESH
    rows = []
    for family, severity in CONDITIONS.items():
        with ExitStack() as stack:
            envs = make_batch(stack, family, severity)
            rows.extend(dict(arm=arm, seed=seed, step=step, **r)
                        for r in rollout(model, envs, family, seeds))
    assert len(rows) == len(seeds)*len(CONDITIONS)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    assert set(TEST).isdisjoint(FRESH) and set(VALID).isdisjoint(FRESH)
    picks = select()
    write_csv(OUT / "picks.csv", picks)
    models = set(map(key, picks))
    existing = set(map(key, read(BASE / "episodes.csv")))
    assert existing == {key(p) for p in picks if p["rule"] in ("final", "constrained")}
    tasks = {"extra": sorted(models-existing), "fresh": sorted(models)}
    print("Frozen picks", len(picks), "models", len(models), "missing", len(tasks["extra"]), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate, (name, k)): (name, k)
                   for name, keys in tasks.items() for k in keys}
        results = {name: {} for name in tasks}
        for future in as_completed(futures):
            name, k = futures[future]
            results[name][k] = future.result()
            print(name, k, len(results[name]), "/", len(tasks[name]), flush=True)
            if len(results[name]) == len(tasks[name]):
                write_csv(OUT / f"{name}.csv", [r for m in tasks[name] for r in results[name][m]])


if __name__ == "__main__":
    main()
