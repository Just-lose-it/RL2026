"""Shared Hopper-v5 environment for calibration, training, and evaluation."""

from math import isfinite

import gymnasium as gym
import numpy as np


FIELDS = {
    "NONE": (None, None),
    "OBS": ("state", "noise_sigma"),
    "ACT": ("action", "noise_sigma"),
    "REW": ("reward", "noise_sigma"),
    "DYN": ("robust_force", "robust_force_sigma"),
}


class PerturbedHopper(gym.Wrapper):
    def __init__(self, family: str, severity: float):
        if family not in FIELDS:
            raise ValueError(f"Unknown family {family!r}; choose from {tuple(FIELDS)}")
        if not isfinite(severity) or severity < 0 or (family == "NONE" and severity):
            raise ValueError("Severity must be finite and nonnegative; NONE requires zero")
        super().__init__(gym.make("Hopper-v5"))
        self.family = family
        self.severity = severity
        self._noise = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._noise = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        noise = float(self._noise.normal(0, self.severity)) if self.severity else 0.0
        action = np.asarray(action)
        if self.family == "ACT":
            action = action + noise

        model = self.unwrapped.model
        if self.family == "DYN" and self.severity:
            # A common fractional torque-gain disturbance across the three motors.
            # Restore the nominal gain even if MuJoCo raises during the step.
            original = model.actuator_gear[:, 0].copy()
            model.actuator_gear[:, 0] = original * max(0.05, 1.0 + noise)
            try:
                obs, reward, terminated, truncated, info = self.env.step(action)
            finally:
                model.actuator_gear[:, 0] = original
        else:
            obs, reward, terminated, truncated, info = self.env.step(action)

        info["nominal_reward"] = float(reward)
        info["clean_torso_height"] = float(obs[0])
        info["clean_root_angle"] = float(obs[1])
        if self.family == "OBS":
            obs = obs + noise
        if self.family == "REW":
            reward += noise
        return obs, reward, terminated, truncated, info


def make_env(family: str = "NONE", severity: float = 0.0) -> PerturbedHopper:
    return PerturbedHopper(family, severity)
