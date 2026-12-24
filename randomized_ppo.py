"""Compare fixed OBS/ACT training to episode-wise randomization of their strengths."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from hopper_env import make_env
from ppo_transfer import TRAIN_FAMILIES, STEPS_PER_ENV


class RandomizedStrength(gym.Wrapper):
    """Fix one noise scale for an episode, resampling independently of the noise."""

    def __init__(self, family, center):
        super().__init__(make_env(family, center))
        self.center = center
        self.rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
        self.env.severity = float(self.rng.uniform(0, 2 * self.center))
        return self.env.reset(seed=seed, options=options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % (len(TRAIN_FAMILIES) * STEPS_PER_ENV):
        parser.error("Steps must be a positive multiple of the rollout size")
    torch.set_num_threads(1)
    config = json.loads(Path("results/experiment_conditions.json").read_text())["severities"]
    factories = [lambda family=family: RandomizedStrength(family, config[family])
                 for family in TRAIN_FAMILIES]
    args.output.mkdir(parents=True, exist_ok=False)
    with closing(DummyVecEnv(factories)) as env:
        policy = PPO("MlpPolicy", env, seed=args.seed, device="cpu", verbose=1,
                     n_steps=STEPS_PER_ENV, batch_size=100, learning_rate=3e-4)
        policy.learn(total_timesteps=args.steps, log_interval=100)
        policy.save(args.output / "policy.zip")
    run = {"seed": args.seed, "steps": policy.num_timesteps,
           "training_ranges": {f: [0, 2 * config[f]] for f in TRAIN_FAMILIES}}
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n")


if __name__ == "__main__":
    main()
