"""Compare uniform and return-weighted PPO on OBS + ACT, holding out DYN."""

import argparse
import csv
import json
from contextlib import closing
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from calibrate import evaluate
from hopper_env import make_env


TRAIN_FAMILIES = ("OBS", "ACT")
TEST_FAMILIES = ("NONE", "OBS", "ACT", "DYN")
STEPS_PER_ENV = 500
RETURN_WINDOW = 20
TEMPERATURE = 1_000.0
AVG_WEIGHT = 0.2


class TransferRolloutBuffer(RolloutBuffer):
    """Apply a positive domain multiplier after standard PPO advantage normalization."""

    def _get_samples(self, batch_inds, env=None):
        batch = super()._get_samples(batch_inds, env)
        advantages = batch.advantages
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        # SB3 flattens in (env, rollout step) order before sampling minibatches.
        domains = batch_inds // self.buffer_size
        multipliers = self.to_torch(self.actor_multipliers[domains])
        return batch._replace(advantages=advantages * multipliers)


class TransferPPO(PPO):
    def train(self):
        means = []
        for family in TRAIN_FAMILIES:
            returns = [episode["r"] for episode in self.ep_info_buffer
                       if episode["train_family"] == family][-RETURN_WINDOW:]
            means.append(float(np.mean(returns)) if returns else None)

        weights = np.full(len(TRAIN_FAMILIES), 1 / len(TRAIN_FAMILIES))
        if self.method == "weighted" and all(mean is not None for mean in means):
            logits = -np.asarray(means) / TEMPERATURE
            weights = np.exp(logits - logits.max())
            weights = (1 - AVG_WEIGHT) * weights / weights.sum() + AVG_WEIGHT / len(weights)
        self.rollout_buffer.actor_multipliers = (len(weights) * weights).astype(np.float32)
        self.weight_log.writerow({
            "timesteps": self.num_timesteps, "obs_recent_return": means[0],
            "act_recent_return": means[1], "obs_weight": weights[0], "act_weight": weights[1],
        })
        # Positive scaling commutes with PPO's min of the two surrogate terms.
        # Entropy, value targets, and critic loss use the original balanced data.
        super().train()

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["weight_log"]


def training_env(family, severity):
    env = make_env(family, severity)
    # Monitor reads the family at episode completion.
    return Monitor(TrainingFamilyInfo(env), info_keywords=("train_family",))


class TrainingFamilyInfo(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["train_family"] = self.env.family
        return obs, reward, terminated, truncated, info


def write_episodes(policy, severities, eval_seed, episodes, path):
    seeds = list(range(eval_seed, eval_seed + episodes))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = None
        for family in TEST_FAMILIES:
            rows = list(evaluate(policy, family, severities[family], seeds))
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            print(f"{family} mean return {np.mean([row['episode_return'] for row in rows]):.2f}",
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("uniform", "weighted"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--eval-seed", type=int, default=30_000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rollout_steps = STEPS_PER_ENV * len(TRAIN_FAMILIES)
    if args.steps < rollout_steps or args.steps % rollout_steps:
        parser.error(f"--steps must be a positive multiple of {rollout_steps}")
    if args.seed < 0 or args.eval_seed < 0 or args.episodes < 1:
        parser.error("Seeds must be nonnegative and episode count must be positive")
    conditions = Path(__file__).with_name("results") / "experiment_conditions.json"
    severities = json.loads(conditions.read_text(encoding="utf-8"))["severities"]
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    run = {
        "method": args.method, "train_seed": args.seed, "steps": args.steps,
        "eval_seed": args.eval_seed, "episodes_per_condition": args.episodes,
        "train_families": TRAIN_FAMILIES, "test_families": TEST_FAMILIES,
        "severities": severities, "recent_episode_window": RETURN_WINDOW,
        "temperature": TEMPERATURE, "uniform_weight_share": AVG_WEIGHT,
    }
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    factories = [lambda family=family: training_env(family, severities[family])
                 for family in TRAIN_FAMILIES]
    with closing(DummyVecEnv(factories)) as env:
        policy = TransferPPO(
            "MlpPolicy", env, seed=args.seed, device="cpu", verbose=1,
            n_steps=STEPS_PER_ENV, batch_size=100, learning_rate=3e-4,
            rollout_buffer_class=TransferRolloutBuffer, normalize_advantage=False,
            stats_window_size=500,
        )
        policy.method = args.method
        with (args.output / "weights.csv").open("w", newline="", encoding="utf-8") as file:
            columns = ("timesteps", "obs_recent_return", "act_recent_return", "obs_weight", "act_weight")
            policy.weight_log = csv.DictWriter(file, fieldnames=columns)
            policy.weight_log.writeheader()
            policy.learn(args.steps, log_interval=100)
        policy.save(args.output / "policy.zip")
    write_episodes(policy, severities, args.eval_seed, args.episodes, args.output / "episodes.csv")


if __name__ == "__main__":
    main()
