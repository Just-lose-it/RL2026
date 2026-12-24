"""Run one paired 2x2 Hopper cell with checkpoints after PPO updates."""

import argparse
import csv
import json
from contextlib import closing
from pathlib import Path

import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from ppo_transfer import TransferPPO, TransferRolloutBuffer, training_env
from train_context import SEVERITIES


RUNS = Path("runs/factorial")
ARMS = ("A", "B", "C", "D")
SEEDS = (11, 22, 33)
CHECKPOINTS = range(50_000, 1_000_001, 50_000)
VALID = range(70_000, 70_020)
TEST = range(71_000, 71_060)
SCORE_WEIGHTS = {"NONE": 0.2, "OBS": 0.4, "ACT": 0.4}
THRESHOLD = 0.90


def settings(arm, seed):
    layout = ["OBS", "ACT"] * 4 + (["OBS", "ACT"] if arm in ("A", "B") else ["NONE", "NONE"])
    return dict(arm=arm, seed=seed, layout=layout, method="weighted" if arm in ("B", "D") else "uniform",
                n_steps=100, steps=1_000_000, batch_size=100, learning_rate=3e-4,
                severities={f: SEVERITIES[f] for f in SCORE_WEIGHTS}, checkpoints=list(CHECKPOINTS),
                validation_seeds=list(VALID), score_weights=SCORE_WEIGHTS, threshold=THRESHOLD,
                test_seeds=list(TEST))


class SnapshotPPO(TransferPPO):
    def train(self):
        super().train()
        if self.num_timesteps in CHECKPOINTS:
            self.weight_log_file.flush()
            path = self.snapshot_dir / f"{self.num_timesteps}.zip"
            tmp = self.snapshot_dir / "writing.zip"
            self.save(tmp)
            tmp.replace(path)
            print(self.snapshot_dir.name, self.num_timesteps, flush=True)

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["snapshot_dir", "weight_log_file"]


def train(arm, seed):
    torch.set_num_threads(1)
    directory = RUNS / f"{arm}-{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    cfg = settings(arm, seed)
    (directory / "run.json").write_text(json.dumps(cfg, indent=2) + "\n")
    factories = [lambda f=f: training_env(f, cfg["severities"][f]) for f in cfg["layout"]]
    with closing(DummyVecEnv(factories)) as env, (directory / "weights.csv").open("w", newline="") as file:
        model = SnapshotPPO("MlpPolicy", env, seed=seed, device="cpu", n_steps=cfg["n_steps"],
                            batch_size=cfg["batch_size"], learning_rate=cfg["learning_rate"],
                            rollout_buffer_class=TransferRolloutBuffer, normalize_advantage=False,
                            stats_window_size=500)
        model.rollout_layout = cfg["layout"]
        model.method = cfg["method"]
        model.snapshot_dir = directory
        model.weight_log_file = file
        fields = ("timesteps", "obs_recent_return", "act_recent_return", "obs_weight",
                  "act_weight", "clean_weight")
        model.weight_log = csv.DictWriter(file, fieldnames=fields)
        model.weight_log.writeheader()
        model.learn(cfg["steps"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    for arm in args.arms:
        train(arm, args.seed)
