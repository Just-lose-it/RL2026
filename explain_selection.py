"""Decompose paired changes in Hopper returns by episode length and reward per executed step."""

from collections import defaultdict
from math import isclose
from statistics import mean

from analyze_checkpoints import (BASE, SELECTION, PRIMARY, RUNS, RULES, model, read, write,
                                 OUT, SIGNALS, STEPS, WINDOWS, describe, spearman)


def measure(rows, seeds):
    assert sorted(int(r["eval_seed"]) for r in rows) == list(seeds)
    total = sum(float(r["episode_return"]) for r in rows)
    steps = sum(int(r["steps"]) for r in rows)
    return total/len(rows), steps/len(rows), total/steps


def decompose(batch, files, seeds):
    groups = defaultdict(list)
    for file in files:
        for row in read(file):
            if row["family"] in PRIMARY:
                groups[(*model(row),row["family"])].append(row)
    picks = {(r["arm"],int(r["seed"]),r["rule"]):r for r in read(SELECTION/"by_seed.csv")
             if r["batch"] == batch}
    values = {}
    for (a,s,rule),p in picks.items():
        for f in PRIMARY:
            scores = measure(groups[(*model(p),f)],seeds)
            assert isclose(scores[0],float(p[f]),abs_tol=1e-8)
            values[a,s,rule,f] = scores
    assert len(values)==len(RUNS)*len(RULES)*len(PRIMARY)
    output = []
    for a,s in RUNS:
        for ref in RULES[:-1]:
            for f in PRIMARY:
                x,l0,q0 = values[a,s,ref,f]
                y,l1,q1 = values[a,s,"constrained",f]
                length = (l1-l0)*(q0+q1)/2
                rate = (q1-q0)*(l0+l1)/2
                assert isclose(length+rate,y-x,abs_tol=1e-8)
                output.append(dict(batch=batch,arm=a,seed=s,reference=ref,family=f,
                                   ref_return=x,selected_return=y,delta=y-x,ref_length=l0,
                                   selected_length=l1,ref_rate=q0,selected_rate=q1,
                                   length_term=length,rate_term=rate))
    return output


def length_correlations():
    lengths = defaultdict(list)
    for path in (BASE/"episodes.csv",SELECTION/"extra.csv",OUT/"additional.csv"):
        for row in read(path):
            if row["family"] in PRIMARY:
                lengths[model(row)].append(int(row["steps"]))
    models = {model(r):r for r in read(OUT/"models.csv")}
    assert lengths.keys()==models.keys() and len(models)==240
    assert all(len(x)==240 for x in lengths.values())
    output = []
    for window, start in WINDOWS.items():
        for signal in SIGNALS:
            by_run = {}
            for arm,seed in RUNS:
                keys = [(arm,seed,t) for t in STEPS if t>=start]
                by_run[f"{arm}_{seed}"] = spearman([float(models[k][signal]) for k in keys],
                                                   [mean(lengths[k]) for k in keys])
            output.append(dict(window=window,signal=signal,**describe(list(by_run.values())),**by_run))
    write("length_correlations.csv",output)


def main():
    length_correlations()
    detail = decompose("original",[BASE/"episodes.csv",SELECTION/"extra.csv"],range(71000,71060))
    detail += decompose("fresh",[SELECTION/"fresh.csv"],range(72000,72060))
    summary = []
    for batch in ("original","fresh"):
        for ref in RULES[:-1]:
            for family in ("all",*PRIMARY):
                rows = [r for r in detail if r["batch"]==batch and r["reference"]==ref
                        and family in ("all",r["family"])]
                metrics = {k:mean(r[k] for r in rows) for k in rows[0]
                           if k not in ("batch","arm","seed","reference","family")}
                assert isclose(metrics["length_term"]+metrics["rate_term"],metrics["delta"],abs_tol=1e-8)
                summary.append(dict(batch=batch,reference=ref,family=family,**metrics))
    write("return_components_by_run.csv",detail)
    write("return_components.csv",summary)


if __name__=="__main__":
    main()
