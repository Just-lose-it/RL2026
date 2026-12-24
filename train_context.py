"""History and clean-mixture ablations for the original return-weighted PPO."""

import argparse
import csv
import json
from contextlib import closing
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from ppo_transfer import TransferPPO, TransferRolloutBuffer, training_env


HISTORY = 3
ROOT = Path("runs/context")
SEVERITIES = json.loads(Path("results/experiment_conditions.json").read_text())["severities"]
LAYOUTS = {"history": ("OBS", "ACT"), "mix": ("OBS", "ACT", "OBS", "ACT", "NONE")}


class WithHistory(gym.Wrapper):
    """Concatenate the current observation and recent observation/command pairs."""

    def __init__(self, env, mask=False):
        super().__init__(env)
        self.mask = mask
        self.n = env.observation_space.shape[0]
        self.stride = self.n + env.action_space.shape[0]
        size = self.n + HISTORY * self.stride
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), dtype=np.float32)

    def _initial(self, obs):
        self.window = np.zeros(self.observation_space.shape, dtype=np.float32)
        for i in range(HISTORY + 1):
            self.window[i*self.stride:i*self.stride+self.n] = obs

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._initial(obs)
        return self.window.copy(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.mask:
            self._initial(obs)
        else:
            # [obs_t, command_{t-1}, obs_{t-1}, ..., command_{t-3}, obs_{t-3}]
            self.window[self.stride:] = self.window[:-self.stride].copy()
            self.window[self.n:self.stride] = action
            self.window[:self.n] = obs
        return self.window.copy(), reward, terminated, truncated, info


def make_training(family, method):
    env = training_env(family, SEVERITIES[family])
    return WithHistory(env) if method == "history" else env


def config(method, seed):
    layout = LAYOUTS[method]
    return dict(method=method, seed=seed, steps=1_000_000, samples_per_env=1000//len(layout),
                layout=list(layout), history=HISTORY if method == "history" else 0,
                train_severities={f: SEVERITIES[f] for f in layout})


def train(method, seed):
    torch.set_num_threads(1)
    out = ROOT / f"{method}-{seed}"
    out.mkdir(parents=True, exist_ok=False)
    settings = config(method, seed)
    (out / "run.json").write_text(json.dumps(settings, indent=2) + "\n")
    factories = [lambda f=f: make_training(f, method) for f in settings["layout"]]
    with closing(DummyVecEnv(factories)) as env:
        algo = TransferPPO("MlpPolicy", env, seed=seed, device="cpu", verbose=1,
                           n_steps=settings["samples_per_env"], batch_size=100, learning_rate=3e-4,
                           rollout_buffer_class=TransferRolloutBuffer, normalize_advantage=False,
                           stats_window_size=500)
        algo.method = "weighted"
        algo.context_method = method
        fields = ["timesteps", "obs_recent_return", "act_recent_return", "obs_weight", "act_weight"]
        if method == "mix":
            algo.clean_mix = True
            fields.append("clean_weight")
        with (out / "weights.csv").open("w", newline="", encoding="utf-8") as file:
            algo.weight_log = csv.DictWriter(file, fieldnames=fields)
            algo.weight_log.writeheader()
            algo.learn(settings["steps"], log_interval=100)
        algo.save(out / "policy.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=LAYOUTS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    train(args.method, args.seed)
