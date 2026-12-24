"""Shared Hopper-v5 environment for calibration, training, and evaluation."""

from math import isfinite

import gymnasium as gym
import mujoco
import numpy as np


FIELDS = {
    "NONE": (None, None),
    "OBS": ("state", "noise_sigma"),
    "ACT": ("action", "noise_sigma"),
    "REW": ("reward", "noise_sigma"),
    "DYN": ("robust_force", "robust_force_sigma"),
    "FRIC": ("contact_friction", "fractional_reduction"),
    "MASS": ("torso_mass_and_inertia", "fractional_increase"),
    "PUSH": ("external_force", "impulse_ns"),
    "DAMP": ("joint_damping", "fractional_increase"),
    "UPHILL": ("slope", "degrees_up"),
    "DOWNHILL": ("slope", "degrees_down"),
}


class PerturbedHopper(gym.Wrapper):
    def __init__(self, family: str, severity: float):
        if family not in FIELDS:
            raise ValueError(f"Unknown family {family!r}; choose from {tuple(FIELDS)}")
        if not isfinite(severity) or severity < 0 or (family == "NONE" and severity):
            raise ValueError("Severity must be finite and nonnegative; NONE requires zero")
        if family == "FRIC" and severity >= 1:
            raise ValueError("FRIC requires a fractional reduction less than one")
        if family in ("UPHILL", "DOWNHILL") and severity >= 90:
            raise ValueError("Slope angle must be below 90 degrees")
        super().__init__(gym.make("Hopper-v5"))
        self.family = family
        self.severity = severity
        self._noise = np.random.default_rng()
        self._step_index = 0
        model = self.unwrapped.model
        if family in ("UPHILL", "DOWNHILL") and severity:
            # Work in coordinates aligned with the surface. Height, torso angle,
            # termination and progress all stay relative to the slope.
            theta = np.deg2rad(severity if family == "UPHILL" else -severity)
            g = np.linalg.norm(model.opt.gravity)
            model.opt.gravity[:] = [-g * np.sin(theta), 0, -g * np.cos(theta)]
        self._torso_id = model.body("torso").id if family in ("MASS", "PUSH") else None
        if family == "FRIC" and severity:
            # Both surfaces contribute to the mixed contact friction.
            model.geom_friction[:, 0] *= 1.0 - severity
        if family == "MASS" and severity:
            model.body_mass[self._torso_id] *= 1.0 + severity
            model.body_inertia[self._torso_id] *= 1.0 + severity
            mujoco.mj_setConst(model, self.unwrapped.data)
        if family == "DAMP" and severity:
            # Only the three driven hinge joints have nonzero passive damping.
            model.dof_damping[model.dof_damping > 0] *= 1.0 + severity

    def reset(self, *, seed=None, options=None):
        self._step_index = 0
        if seed is not None:
            self._noise = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        return self.env.reset(seed=seed, options=options)

    def _push_due(self):
        return self._step_index % 100 == 50

    def step(self, action):
        noise = 0.0
        if self.family in ("OBS", "ACT", "REW", "DYN") and self.severity:
            noise = float(self._noise.normal(0, self.severity))
        action = np.asarray(action)
        if self.family == "ACT":
            action = action + noise

        model = self.unwrapped.model
        self._step_index += 1
        if self.family == "PUSH" and self.severity and self._push_due():
            # One control interval of backward force yields the specified impulse.
            applied = self.unwrapped.data.xfrc_applied[self._torso_id]
            original_force = applied[0]
            applied[0] -= self.severity / self.unwrapped.dt
            try:
                obs, reward, terminated, truncated, info = self.env.step(action)
            finally:
                applied[0] = original_force
        elif self.family == "DYN" and self.severity:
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
