"""Complete the 71xxx test cohort for all snapshots. Resume from per-model files."""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import monotonic

from analyze_factorial import read
from evaluate_factorial import ARMS, CHECKPOINTS, CONDITIONS, SEEDS, TEST, write_csv
from evaluate_selection import BASE, OUT as SELECTION, evaluate, key


OUT = Path("results/checkpoints")
CACHE = Path("runs/checkpoint-tests")
MODELS = {(a, s, t) for a in ARMS for s in SEEDS for t in CHECKPOINTS}
EXPECTED = {(f, s) for f in CONDITIONS for s in TEST}


def verify(rows, model):
    assert len(rows) == len(EXPECTED)
    assert {(r["family"], int(r["eval_seed"])) for r in rows} == EXPECTED
    for r in rows:
        assert key(r) == model and math.isfinite(float(r["episode_return"]))
        assert 1 <= int(r["steps"]) <= 1000
        assert int(r["completed"]) == int(int(r["steps"]) == 1000 and not int(r["terminated"]))


def archived():
    groups = {}
    for file in (BASE / "episodes.csv", SELECTION / "extra.csv"):
        for row in read(file):
            groups.setdefault(key(row), []).append(row)
    assert set(groups) == set(map(key, read(SELECTION / "picks.csv"))) <= MODELS
    for k, rows in groups.items():
        verify(rows, k)
    return groups


def path(model):
    return CACHE / ("{}-{}-{}.csv".format(*model))


def test_one(model):
    file = path(model)
    rows = evaluate(("extra", model))  # Original test seeds, never the 72xxx replication.
    verify(rows, model)
    tmp = file.with_suffix(".tmp")
    write_csv(tmp, rows)
    tmp.replace(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    start = monotonic()
    old = archived()
    missing = sorted(MODELS - old.keys())
    todo = [k for k in missing if not path(k).exists()]
    print(f"Archived {len(old)}, cached {len(missing)-len(todo)}, pending {len(todo)}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(test_one,k): k for k in todo}
        for i, result in enumerate(as_completed(futures), 1):
            result.result()
            print(f"{i}/{len(todo)} {futures[result]} {monotonic()-start:.1f}s", flush=True)
    new = []
    for k in missing:
        rows = read(path(k))
        verify(rows,k)
        new.extend(rows)
    write_csv(OUT / "additional.csv", new)
    print(f"Verified {len(new)} new + {sum(map(len,old.values()))} archived episodes")


if __name__ == "__main__":
    main()
