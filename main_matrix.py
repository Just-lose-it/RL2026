"""Train and evaluate single-condition PPO policies for the Hopper transfer matrix."""

import argparse
import csv
import hashlib
import json
import platform
import time
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from hopper_env import make_env


ROOT = Path(__file__).resolve().parent
CONDITIONS = json.loads((ROOT / "results/experiment_conditions.json").read_text())["severities"]
TRAIN_SEEDS = (11, 22, 33)
EVAL_SEEDS = tuple(range(40_000, 40_020))
TRAIN_STEPS = 1_000_000
PPO_CONFIG = {"n_steps": 1000, "batch_size": 100, "learning_rate": 3e-4}
EPISODE_FIELDS = (
    "train_family", "test_family", "train_seed", "eval_seed", "train_severity",
    "test_severity", "episode_return", "nominal_reward_sum", "steps", "terminated",
    "truncated", "fell", "end_torso_height", "gait_regularity", "gait_detected",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_path(output, family, seed):
    return output / "runs" / f"{family}-{seed}"


def training_config(family, seed, steps):
    return {
        "env": "Hopper-v5",
        "algo": "stable_baselines3.PPO",
        "policy": "MlpPolicy",
        "train_family": family,
        "train_severity": CONDITIONS[family],
        "train_seed": seed,
        "total_steps": steps,
        "device": "cpu",
        "ppo_overrides": PPO_CONFIG,
        "python": platform.python_version(),
        "dependencies": {
            name: version(name) for name in ("gymnasium", "mujoco", "stable-baselines3", "torch", "numpy")
        },
        "environment_sha256": sha256(ROOT / "hopper_env.py"),
        "entrypoint_sha256": sha256(Path(__file__)),
    }


def read_run(directory, family, seed, steps):
    record = json.loads((directory / "run.json").read_text())
    expected = training_config(family, seed, steps)
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Training protocol mismatch in {directory}")
    if sha256(directory / "policy.zip") != record["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch in {directory}")
    return record


def train(output, family, seed, steps):
    destination = run_path(output, family, seed)
    if destination.exists():
        read_run(destination, family, seed, steps)
        print(f"Reusing {destination}", flush=True)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    record = training_config(family, seed, steps)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        staging = Path(temp)
        start = time.perf_counter()
        with closing(Monitor(make_env(family, CONDITIONS[family]), str(staging / "monitor.csv"))) as env:
            model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=0, **PPO_CONFIG)
            model.learn(total_timesteps=steps)
            if model.num_timesteps != steps:
                raise ValueError(f"Expected {steps} steps, got {model.num_timesteps}")
            model.save(staging / "policy.zip")
        record["wallclock_s"] = round(time.perf_counter() - start, 3)
        record["checkpoint_sha256"] = sha256(staging / "policy.zip")
        record["effective_ppo_config"] = {
            key: getattr(model, key)
            for key in ("gamma", "gae_lambda", "n_epochs", "normalize_advantage", "ent_coef",
                        "vf_coef", "max_grad_norm", "target_kl", "policy_kwargs")
        }
        record["effective_ppo_config"]["clip_range"] = model.clip_range(1.0)
        (staging / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        staging.rename(destination)
    print(f"Trained {family}/{seed} in {record['wallclock_s']:.1f} s", flush=True)


def gait_diagnostics(angles):
    """Return the strongest positive root-angle autocorrelation peak and its detection flag."""
    signal = np.asarray(angles) - np.mean(angles)
    energy = float(signal @ signal)
    if len(signal) < 40 or energy < 1e-12:
        return 0.0, False
    max_lag = min(200, len(signal) // 2)
    # Search for local peaks, excluding the low-lag shoulder of the zero-lag peak.
    correlation = np.correlate(signal, signal, mode="full")[len(signal) - 1:] / energy
    peak = max(
        (float(correlation[lag]) for lag in range(10, max_lag + 1)
         if correlation[lag - 1] < correlation[lag] >= correlation[lag + 1]),
        default=0.0,
    )
    return max(0.0, peak), peak >= 0.5


def evaluate_episodes(policy, train_family, train_seed, test_family):
    with closing(make_env(test_family, CONDITIONS[test_family])) as env:
        for eval_seed in EVAL_SEEDS:
            observation, _ = env.reset(seed=eval_seed)
            episode_return = nominal_sum = 0.0
            angles = []
            while True:
                action, _ = policy.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                episode_return += reward
                nominal_sum += info["nominal_reward"]
                angles.append(info["clean_root_angle"])
                if terminated or truncated:
                    break
            regularity, detected = gait_diagnostics(angles)
            yield {
                "train_family": train_family, "test_family": test_family,
                "train_seed": train_seed, "eval_seed": eval_seed,
                "train_severity": CONDITIONS[train_family], "test_severity": CONDITIONS[test_family],
                "episode_return": episode_return, "nominal_reward_sum": nominal_sum,
                "steps": len(angles), "terminated": bool(terminated), "truncated": bool(truncated),
                "fell": bool(terminated), "end_torso_height": info["clean_torso_height"],
                "gait_regularity": regularity, "gait_detected": detected,
            }


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".csv-", dir=path.parent) as temp:
        staged = Path(temp) / path.name
        with staged.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(path)


def cell_path(output, family, seed, test_family):
    return output / "cells" / f"{family}-{seed}__{test_family}.csv"


def read_cell(path, family, seed, test_family):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != EPISODE_FIELDS:
            raise ValueError(f"Unexpected CSV header in {path}")
        rows = list(reader)
    if [int(row["eval_seed"]) for row in rows] != list(EVAL_SEEDS):
        raise ValueError(f"Missing, duplicate, or out-of-order eval seeds in {path}")
    for row in rows:
        if (row["train_family"], int(row["train_seed"]), row["test_family"]) != (family, seed, test_family):
            raise ValueError(f"Unexpected training or testing identity in {path}")
        if (float(row["train_severity"]), float(row["test_severity"])) != (CONDITIONS[family], CONDITIONS[test_family]):
            raise ValueError(f"Unexpected severity in {path}")
        numeric_fields = ("episode_return", "nominal_reward_sum", "end_torso_height", "gait_regularity")
        if not all(np.isfinite(float(row[field])) for field in numeric_fields):
            raise ValueError(f"Nonfinite metric in {path}")
        if (row["terminated"], row["truncated"]) == ("False", "False") or not 1 <= int(row["steps"]) <= 1000:
            raise ValueError(f"Incomplete or invalid episode in {path}")
        if row["fell"] != row["terminated"]:
            raise ValueError(f"Inconsistent fall flag in {path}")
        if row["episode_return"] != row["nominal_reward_sum"]:
            raise ValueError(f"Reward mismatch with REW excluded in {path}")
    return rows


def evaluate(output, family, seed, steps, tests):
    directory = run_path(output, family, seed)
    read_run(directory, family, seed, steps)
    pending = []
    for test_family in tests:
        path = cell_path(output, family, seed, test_family)
        if path.exists():
            read_cell(path, family, seed, test_family)
        else:
            pending.append((test_family, path))
    if pending:
        policy = PPO.load(directory / "policy.zip", device="cpu")
        for test_family, path in pending:
            write_csv(path, EPISODE_FIELDS, evaluate_episodes(policy, family, seed, test_family))
            read_cell(path, family, seed, test_family)
            print(f"Evaluated {family}/{seed} -> {test_family}: {len(EVAL_SEEDS)} episodes", flush=True)


def collect(output, families, seeds, steps, label):
    rows_by_test = {family: [] for family in families}
    manifest = []
    for family in families:
        for seed in seeds:
            directory = run_path(output, family, seed)
            record = read_run(directory, family, seed, steps)
            manifest.append({
                key: record[key] for key in ("algo", "env", "train_family", "train_severity",
                                            "train_seed", "total_steps", "wallclock_s", "checkpoint_sha256")
            } | {"ckpt_path": (directory / "policy.zip").relative_to(output),
                 "config_path": (directory / "run.json").relative_to(output)})
            for test_family in families:
                path = cell_path(output, family, seed, test_family)
                rows_by_test[test_family].extend(read_cell(path, family, seed, test_family))
    destination = output / label
    for family, rows in rows_by_test.items():
        write_csv(destination / f"eval_{family}.csv", EPISODE_FIELDS, rows)
    write_csv(destination / "manifest.csv", tuple(manifest[0]), manifest)
    print(f"Validated {len(manifest)} checkpoints and {sum(map(len, rows_by_test.values()))} episodes -> {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/main-matrix")
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--family", choices=CONDITIONS, required=True)
        command.add_argument("--seed", type=int, choices=TRAIN_SEEDS, required=True)
        if name == "evaluate":
            command.add_argument("--tests", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    collection = commands.add_parser("collect")
    collection.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % PPO_CONFIG["n_steps"]:
        parser.error("--steps must be a positive multiple of the PPO rollout size")
    if args.steps != TRAIN_STEPS and args.output.resolve() == ROOT / "runs/main-matrix":
        parser.error("Use a separate --output directory for short runs")
    torch.set_num_threads(1)
    if args.command == "train":
        train(args.output, args.family, args.seed, args.steps)
    elif args.command == "evaluate":
        evaluate(args.output, args.family, args.seed, args.steps, args.tests)
    elif args.pilot:
        collect(args.output, ("NONE", "OBS"), (TRAIN_SEEDS[0],), args.steps, "pilot-2x2")
    else:
        collect(args.output, tuple(CONDITIONS), TRAIN_SEEDS, args.steps, "full-4x4")


if __name__ == "__main__":
    main()
