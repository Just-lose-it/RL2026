"""Reproduce the within-run analyses from CSV alone (Python 3.12)."""

import csv
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import correlation, mean, median, stdev


BASE = Path("results/factorial")
SELECTION = Path("results/selection")
OUT = Path("results/checkpoints")
SEEDS = (11, 22, 33)
RUNS = tuple(product("ABCD", SEEDS))
STEPS = range(50_000, 1_000_001, 50_000)
MODELS = {(*run, step) for run in RUNS for step in STEPS}
PRIMARY = ("FRIC", "MASS", "DAMP", "RANDOM_PUSH")
TESTS = ("NONE", "FRIC", "MASS", "DAMP", "UPHILL", "DOWNHILL", "PUSH", "RANDOM_PUSH")
SOURCES = ("NONE", "OBS", "ACT")
SIGNALS = ("step", "clean", "obs", "act", "noise", "average", "completion", "constrained")
RULES = ("final", "clean", "noise", "average", "constrained")
WINDOWS = {"full": STEPS[0], "late": 500_000}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def write(name, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/name).open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def model(r):
    return r["arm"], int(r["seed"]), int(r["step"])


def load_cells(paths, families, seeds, expected_models=MODELS):
    """Each (model, condition, reset seed) must be present exactly once."""
    cells = defaultdict(dict)
    for path in paths:
        for r in read(path):
            m, family, seed = model(r), r["family"], int(r["eval_seed"])
            steps, done, complete = (int(r[k]) for k in ("steps", "terminated", "completed"))
            ret = float(r["episode_return"])
            assert math.isfinite(ret) and 1 <= steps <= 1000 and done in (0,1)
            assert complete == (steps == 1000 and not done)
            cell = cells[m,family]
            assert seed not in cell
            cell[seed] = ret, complete
    assert set(cells) == set(product(expected_models, families))
    assert all(sorted(cell) == list(seeds) for cell in cells.values())
    return cells


def validation():
    cells = load_cells([BASE/"validation.csv"], SOURCES, range(70000,70020))
    result = {}
    for r in read(BASE/"candidates.csv"):
        m = model(r)
        assert m not in result
        clean, obs, act = [mean(v for v,_ in cells[m,f].values()) for f in SOURCES]
        n = sum(c for _,c in cells[m,"NONE"].values())
        score = .2*clean + .4*obs + .4*act
        for field,value in zip((*SOURCES, "completed", "score"), (clean,obs,act,n,score)):
            assert math.isclose(float(r[field]), value, abs_tol=1e-8)
        result[m] = dict(arm=m[0], seed=m[1], step=m[2], clean=clean, obs=obs, act=act,
                         noise=(obs+act)/2, average=score, completion=n/20,
                         constrained=(min(n,18),score))
    assert set(result) == MODELS
    # The lexicographic key is a ranking, not an extra environment return.
    for run in RUNS:
        candidates = [result[(*run,t)] for t in STEPS]
        ordered = sorted(set(r["constrained"] for r in candidates))
        for row in candidates:
            row["constrained"] = ordered.index(row["constrained"])+1
    picks = {}
    for p in read(SELECTION/"picks.csv"):
        a,s,t = model(p)
        rule = p["rule"]
        metric = "step" if rule == "final" else rule
        assert max(STEPS, key=lambda i: result[a,s,i][metric]) == t
        assert (a,s,rule) not in picks
        picks[a,s,rule] = t
    assert set(picks) == {(*run,r) for run in RUNS for r in RULES}
    return result, picks


def add_test(data, files):
    groups = load_cells(files, TESTS, range(71000,71060), set(data))
    for m, r in data.items():
        for f in TESTS:
            r[f] = mean(v for v,_ in groups[m,f].values())
        r["unseen"] = mean(r[f] for f in PRIMARY)
        r["test_completion"] = mean(c for _,c in groups[m,"NONE"].values())
        for parity in (0,1):
            r[f"half{parity}"] = mean(v for f in PRIMARY
                                      for s,(v,_) in groups[m,f].items() if s%2 == parity)
        assert math.isclose((r["half0"]+r["half1"])/2,r["unseen"])
    for r in read(SELECTION/"by_seed.csv"):
        if r["batch"] == "original" and model(r) in data:
            for field in (*TESTS, "unseen"):
                assert math.isclose(data[model(r)][field], float(r[field]), abs_tol=1e-8)
    print(f"Verified {len(groups)} cells, {sum(map(len,groups.values()))} test episodes")


def spearman(x, y):
    if len(set(x)) == 1 or len(set(y)) == 1:
        return None
    return correlation(x,y,method="ranked")


def partial(rxy, rxt, ryt):
    """Rank correlation after linear residualization on the third variable's ranks."""
    if None in (rxy,rxt,ryt) or max(abs(rxt),abs(ryt)) >= 1-1e-12:
        return None
    return (rxy-rxt*ryt)/math.sqrt((1-rxt**2)*(1-ryt**2))


def describe(values):
    valid = [x for x in values if x is not None]
    return dict(n=len(valid), positive=sum(x>0 for x in valid),
                mean=mean(valid) if valid else None, median=median(valid) if valid else None,
                sd=stdev(valid) if len(valid)>1 else None)


def correlations(data):
    by_run, summary, matrix = [], [], []
    for window, start in WINDOWS.items():
        estimates = defaultdict(list)
        pairs = defaultdict(list)
        for a,s in RUNS:
            rows = [data[a,s,t] for t in STEPS if t >= start]
            columns = {k:[r[k] for r in rows] for k in (*SIGNALS,"unseen",*TESTS)}
            controls = {z:{k:spearman(v,columns[z]) for k,v in columns.items()}
                        for z in ("step","clean","noise")}
            for x in SIGNALS:
                for y in ("unseen",*TESTS):
                    rho = spearman(columns[x],columns[y])
                    adj = {"partial_"+z:partial(rho,c[x],c[y]) for z,c in controls.items()}
                    by_run.append(dict(window=window,arm=a,seed=s,points=len(rows),signal=x,
                                       target=y,rho=rho,**adj))
                    estimates[x,y].append((rho,adj))
            for x,y in product(TESTS,repeat=2):
                pairs[x,y].append(spearman(columns[x],columns[y]))
        for (x,y),values in estimates.items():
            raw, adj = zip(*values)
            row = dict(window=window,signal=x,target=y,**describe(raw))
            for field in adj[0]:
                stats = describe([r[field] for r in adj])
                row[field+"_n"] = stats["n"]
                row[field] = stats["mean"]
            summary.append(row)
        for (x,y),values in pairs.items():
            matrix.append(dict(window=window,left=x,right=y,**describe(values)))
    write("correlation_by_run.csv",by_run)
    write("correlations.csv",summary)
    write("cross_environment.csv",matrix)


def learning(data):
    curves = []
    for a in ("all",*"ABCD"):
        for t in STEPS:
            rows = [data[b,s,t] for b,s in RUNS if a in ("all",b)]
            curves.append(dict(arm=a,step=t,n=len(rows),
                               **{k:mean(r[k] for r in rows)
                                  for k in ("clean","noise","average","completion","unseen",*TESTS)},
                               unseen_sd=stdev(r["unseen"] for r in rows)))
    write("learning.csv",curves)


def oracle(data, picks):
    """Compare prespecified rules with a retrospective maximum, plus a split-sample check."""
    gaps, summary = [], []
    for a,s in RUNS:
        rows = [data[a,s,t] for t in STEPS]
        best = max(rows,key=lambda r:r["unseen"])
        half0 = max(rows,key=lambda r:r["half0"])
        half1 = max(rows,key=lambda r:r["half1"])
        # Select on 30 even seeds and score on the odd 30, then reverse.
        cross = (half0["half1"] + half1["half0"])/2
        for rule in RULES:
            selected = data[a,s,picks[a,s,rule]]
            value = selected["unseen"]
            gaps.append(dict(arm=a,seed=s,rule=rule,step=selected["step"],unseen=value,
                             best_step=best["step"],best_return=best["unseen"],gap=best["unseen"]-value,
                             rank=1+sum(r["unseen"]>value for r in rows),
                             even_pick=half0["step"],odd_pick=half1["step"],
                             split_reference=cross,split_gap=cross-value))
    for rule in RULES:
        rows = [r for r in gaps if r["rule"] == rule]
        summary.append(dict(rule=rule,**{k:mean(r[k] for r in rows) for k in
                                         ("unseen","best_return","gap","rank","split_reference","split_gap")},
                            top1=sum(r["rank"]==1 for r in rows),top3=sum(r["rank"]<=3 for r in rows)))
    write("oracle_by_run.csv",gaps)
    write("oracle_summary.csv",summary)


def main():
    data,picks = validation()
    add_test(data,[BASE/"episodes.csv", SELECTION/"extra.csv", OUT/"additional.csv"])
    write("models.csv",[data[m] for m in sorted(data)])
    correlations(data)
    learning(data)
    oracle(data,picks)
    print("Audited 240 checkpoints, 60 selections, 12 paired training trajectories.")


if __name__ == "__main__":
    main()
