"""Select PPO snapshots on source conditions and compare frozen models on held-out shifts."""

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from evaluate_consistency import CONDITIONS
from evaluate_persistent_act import FOLLOWUP, SHIFTS, ScheduledPush, schedule
from hopper_env import make_env
from train_factorial import (ARMS, CHECKPOINTS, RUNS, SCORE_WEIGHTS, SEEDS, SEVERITIES,
                             TEST, THRESHOLD, VALID, settings)
from validate_physical_shifts import load_policy


OUT = Path("results/factorial")
FINAL = CHECKPOINTS[-1]
WIDTH = 20


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(arm, seed, step):
    directory = RUNS / f"{arm}-{seed}"
    cfg = settings(arm, seed)
    assert json.loads((directory / "run.json").read_text()) == cfg
    model = load_policy(directory / f"{step}.zip")
    assert model.num_timesteps == step and model.seed == seed and model.method == cfg["method"]
    assert model.n_steps == 100 and model.n_envs == 10 and model.batch_size == 100
    assert model.rollout_layout == cfg["layout"] and model._n_updates == step // 100
    return model


def make_batch(stack, family, severity):
    return [stack.enter_context(closing(ScheduledPush() if family == "RANDOM_PUSH"
                                        else make_env(family, severity))) for _ in range(WIDTH)]


@torch.inference_mode()
def rollout(model, envs, family, seeds):
    """Fixed-size inference batches. Ended environments never receive another step."""
    assert len(seeds) % WIDTH == 0
    for start in range(0, len(seeds), WIDTH):
        batch = seeds[start:start+WIDTH]
        obs = np.array([e.reset(seed=s)[0] for e, s in zip(envs, batch)], dtype=np.float32)
        total = np.zeros(WIDTH)
        active = list(range(WIDTH))
        for t in range(1, 1001):
            commands = model.predict(obs, deterministic=True)[0]
            remaining = []
            for i in active:
                env = envs[i]
                ob, reward, term, trunc, _ = env.step(commands[i])
                obs[i] = ob
                total[i] += reward
                if not (term or trunc):
                    remaining.append(i)
                    continue
                if family == "RANDOM_PUSH":
                    assert env.applied == [k for k in schedule(batch[i]) if k <= t]
                yield dict(family=family, eval_seed=batch[i], steps=t, episode_return=float(total[i]),
                           completed=int(t == 1000 and not term), terminated=int(term))
            active = remaining
            if not active:
                break
        assert not active and np.isfinite(total).all()


def summarize_candidate(step, rows):
    scores = {}
    for family in SCORE_WEIGHTS:
        group = [r for r in rows if r["family"] == family]
        assert sorted(r["eval_seed"] for r in group) == list(VALID)
        scores[family] = mean(r["episode_return"] for r in group)
    completed = sum(r["completed"] for r in rows if r["family"] == "NONE")
    return dict(step=step, **scores, completed=completed, eligible=int(completed/len(VALID) >= THRESHOLD),
                score=sum(weight*scores[f] for f, weight in SCORE_WEIGHTS.items()))


def choose(candidates):
    # Among eligible candidates maximize the score. If none qualify, rank by
    # clean completion count then score. Prefer the earlier step on exact ties.
    return max(candidates, key=lambda c: (c["eligible"], 0 if c["eligible"] else c["completed"],
                                          c["score"], -c["step"]))


def validate(task):
    arm, seed, wait = task
    directory = RUNS / f"{arm}-{seed}"
    results, trace = [], []
    with ExitStack() as stack:
        envs = {f: make_batch(stack, f, SEVERITIES[f]) for f in SCORE_WEIGHTS}
        for step in CHECKPOINTS:
            deadline = time.monotonic() + wait
            while not (directory / f"{step}.zip").exists() and time.monotonic() < deadline:
                time.sleep(2)
            model = load(arm, seed, step)
            rows = [dict(arm=arm, seed=seed, step=step, **r) for f in SCORE_WEIGHTS
                    for r in rollout(model, envs[f], f, VALID)]
            results.extend(rows)
            trace.append(dict(arm=arm, seed=seed, **summarize_candidate(step, rows)))
    selected = choose(trace)
    write_csv(directory / "validation.csv", results)
    print("selected", arm, seed, selected["step"], selected["completed"], flush=True)
    return results, trace, selected


def test_models(selected):
    arm, seed = selected["arm"], selected["seed"]
    models = {k: load(arm, seed, k) for k in sorted({selected["step"], FINAL})}
    results = []
    for family, severity in CONDITIONS.items():
        with ExitStack() as stack:
            envs = make_batch(stack, family, severity)
            for step, model in models.items():
                for r in rollout(model, envs, family, TEST):
                    results.append(dict(arm=arm, seed=seed, step=step, **r))
    print("tested", arm, seed, len(results), flush=True)
    return results


def summarize_test(rows, selected):
    summaries = []
    for pick in selected:
        arm, seed = pick["arm"], pick["seed"]
        for mode, step in (("final", FINAL), ("selected", pick["step"])):
            data = [r for r in rows if r["seed"] == seed and r["arm"] == arm and r["step"] == step]
            scores = {}
            for f in CONDITIONS:
                subset = [r for r in data if r["family"] == f]
                assert sorted(r["eval_seed"] for r in subset) == list(TEST)
                scores[f] = mean(r["episode_return"] for r in subset)
            clean = [r for r in data if r["family"] == "NONE"]
            pushes = [r for r in data if r["family"] == "RANDOM_PUSH"]
            unseen = mean(scores[f] for f in SHIFTS)
            summaries.append(dict(arm=arm, seed=seed, mode=mode, step=step, **scores, unseen=unseen,
                                  retention=unseen/scores["NONE"],
                                  clean_success=mean(r["completed"] for r in clean),
                                  clean_length=mean(r["steps"] for r in clean),
                                  survival=mean(r["steps"] > schedule(r["eval_seed"])[1]+FOLLOWUP
                                                for r in pushes)))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--wait", type=int, default=0, help="Seconds to wait for each snapshot")
    parser.add_argument("--phase", choices=("validate", "test", "both"), default="both")
    args = parser.parse_args()
    # B and D may finish earlier in the two-wave launch.
    tasks = [(a, s, args.wait) for a in ("B", "D", "A", "C") for s in SEEDS]
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase != "test":
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            batches = list(pool.map(validate, tasks))
        write_csv(OUT / "validation.csv", [r for b in batches for r in b[0]])
        write_csv(OUT / "candidates.csv", [r for b in batches for r in b[1]])
        (OUT / "selected.json").write_text(json.dumps([b[2] for b in batches], indent=2)+"\n")
    if args.phase != "validate":
        selected = json.loads((OUT / "selected.json").read_text())
        assert sorted((r["arm"], r["seed"]) for r in selected) == [(a,s) for a in ARMS for s in SEEDS]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [r for group in pool.map(test_models, selected) for r in group]
        write_csv(OUT / "episodes.csv", rows)
        write_csv(OUT / "by_seed.csv", summarize_test(rows, selected))


if __name__ == "__main__":
    main()
