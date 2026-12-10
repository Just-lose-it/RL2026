"""Train a replacement nominal PPO reference when no checkpoint is available."""

import argparse
from contextlib import closing
from pathlib import Path

import torch
from stable_baselines3 import PPO

from hopper_env import make_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("runs/reference.zip"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.output.exists():
        parser.error(f"Checkpoint already exists at {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with closing(make_env()) as env:
        model = PPO(
            "MlpPolicy", env, seed=args.seed, device="cpu", verbose=1,
            n_steps=1_000, batch_size=100, learning_rate=3e-4,
        )
        model.learn(total_timesteps=args.steps, log_interval=20)
        model.save(args.output)
    print(f"Saved {args.output} after {model.num_timesteps} environment steps")


if __name__ == "__main__":
    main()
