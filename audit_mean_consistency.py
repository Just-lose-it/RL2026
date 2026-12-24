"""Validate paired returns and compare the local penalty with shared OBS noise."""

import csv
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from evaluate_consistency import (CONDITIONS, MEAN_METHODS, MEAN_OUT, METHODS, OUT, SEEDS,
                                  RAMP_CONTROLS, RAMP_METHODS, RAMP_OUT, SHIFTS, TRAIN_SEEDS,
                                  load_checkpoint, schedule, shared_probes)


def verify_episodes(report, folder, archive, controls):
    with (folder / "episodes.csv").open(encoding="utf-8", newline="") as file:
        episodes = list(csv.DictReader(file))
    methods = tuple(report)
    assert len(episodes) == len(methods)*len(TRAIN_SEEDS)*len(CONDITIONS)*len(SEEDS)
    previous = json.loads((archive / "summary.json").read_text())["outcomes"]
    for method in methods:
        cells = report[method]
        for family in CONDITIONS:
            if method in controls:
                assert cells[family] == previous[method][family]
            for seed in TRAIN_SEEDS:
                rows = [e for e in episodes if e["method"] == method and e["family"] == family
                        and int(e["train_seed"]) == seed]
                assert sorted(int(e["eval_seed"]) for e in rows) == list(SEEDS)
                r = mean(float(e["episode_return"]) for e in rows)
                np.testing.assert_allclose(r, cells[family]["by_seed"][str(seed)]["return"])
                for row in rows:
                    n = int(row["steps"])
                    assert 1 <= n <= 1000
                    assert row["episode_return"] == row["nominal_reward_sum"]
                    if family == "RANDOM_PUSH":
                        events = schedule(int(row["eval_seed"]))
                        assert list(map(int, row["applied_pushes"].split())) == [t for t in events if t <= n]
        expected = mean(cells[f]["return"] for f in SHIFTS)
        np.testing.assert_allclose(expected, cells["metrics"]["unseen"])
    print(f"Verified {len(episodes)} paired episodes including all archived controls")


def decompose(report, folder, methods):
    """Symmetric difference of nominal return times own return retention."""
    baseline = report["weighted"]
    data = {}
    for method in methods:
        rows = []
        for seed in map(str, TRAIN_SEEDS):
            old, new = baseline, report[method]
            b0, b1 = (c["NONE"]["by_seed"][seed]["return"] for c in (old, new))
            m0, m1 = (c["metrics"]["by_seed"][seed] for c in (old, new))
            r0, r1 = m0["retention"], m1["retention"]
            db = (b1-b0)*(r1+r0)/2
            dr = (r1-r0)*(b1+b0)/2
            diff = m1["unseen"] - m0["unseen"]
            np.testing.assert_allclose(db+dr, diff)
            rows.append(dict(seed=seed, baseline=db, retention=dr, delta=diff))
        means = {k: mean(r[k] for r in rows) for k in ("baseline", "retention", "delta")}
        data[method] = dict(by_seed=rows, average=means)
    (folder / "decomposition.json").write_text(json.dumps(data, indent=2) + "\n")


def audit_probes(report, folder):
    obs, delta = shared_probes()
    # Reuse the first component on all 11 channels, as in hopper_env's OBS family.
    shared = delta[:, :1]
    table = []
    for method in report:
        cells = report[method]
        for seed in TRAIN_SEEDS:
            model = load_checkpoint(method, seed)
            row = {"method": method, "seed": seed}
            action = model.predict(obs, deterministic=True)[0]
            for name, noise in (("independent_005", delta), ("shared_005", shared),
                                ("shared_032", shared * (0.32 / 0.05))):
                other = model.predict(obs + noise, deterministic=True)[0]
                row[name] = float(np.linalg.norm(action - other, axis=1).mean())
            metrics = cells["metrics"]["by_seed"][str(seed)]
            np.testing.assert_allclose(row["independent_005"], metrics["action_change"], rtol=1e-5)
            row.update(raw_squared_change=metrics["mean_square"], policy_std=metrics["policy_std"],
                       clean=cells["NONE"]["by_seed"][str(seed)]["return"], unseen=metrics["unseen"],
                       slope=metrics["slope"], retention=metrics["retention"],
                       second_push_survival=metrics["survival"])
            table.append(row)
        print(method, {k: round(mean(r[k] for r in table if r["method"] == method), 4)
                       for k in ("independent_005", "shared_005", "shared_032")})
    with (folder / "by_seed.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def audit_schedule():
    runs = Path("runs/consistency")
    audit = {}
    for seed in TRAIN_SEEDS:
        with (runs / f"ramp-{seed}/weights.csv").open() as file:
            ramp = list(csv.DictReader(file))
        with Path(f"runs/ppo-transfer/weighted-{seed}/weights.csv").open() as file:
            reference = list(csv.DictReader(file))
        with (runs / f"mean0.037625-{seed}/weights.csv").open() as file:
            fixed = list(csv.DictReader(file))
        assert len(ramp) == len(reference) == len(fixed) == 1000
        for i, (a, b, c) in enumerate(zip(ramp, reference, fixed), 1):
            assert int(a["timesteps"]) == int(b["timesteps"]) == int(c["timesteps"]) == i*1000
            if i <= 700:
                assert all(a[k] == b[k] for k in b), (seed, i)
        coef = np.array([float(row["lambda"]) for row in ramp])
        np.testing.assert_allclose(coef, np.maximum(np.arange(1, 1001)-700, 0)/1200)
        constant = json.loads((runs / f"mean0.037625-{seed}/run.json").read_text())["consistency"]
        assert "ramp_start" not in constant
        np.testing.assert_allclose(coef.mean(), constant["lambda"])
        audit[seed] = {"matched_rollouts": 700, "coefficient_sum": coef.sum(),
                       "fixed_coefficient": constant["lambda"], "final_coefficient": coef[-1]}
    (RAMP_OUT / "schedule_check.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("Verified all coefficients and all 2100 pre-ramp weight and reward records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ramp", action="store_true")
    if parser.parse_args().ramp:
        folder, archive, controls, methods = RAMP_OUT, MEAN_OUT, RAMP_CONTROLS, RAMP_METHODS
        audit_schedule()
    else:
        folder, archive, controls, methods = MEAN_OUT, OUT, METHODS, MEAN_METHODS
    outcomes = json.loads((folder / "summary.json").read_text())["outcomes"]
    assert tuple(outcomes) == controls + methods
    verify_episodes(outcomes, folder, archive, controls)
    decompose(outcomes, folder, methods)
    audit_probes(outcomes, folder)
