"""Numerical checks for the regularizer, unregularized update, and slope physics."""

import csv
import io
from contextlib import closing

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv
from torch.distributions import kl_divergence

from hopper_env import make_env
from ppo_transfer import (ConsistentPPO, OBS_JITTER, TransferPPO, TransferRolloutBuffer,
                          consistency_coefficient, local_kl, local_mean_square, training_env)


def short_run(learner, coefficient=None, kind="kl", ramp_start=None):
    with closing(DummyVecEnv([lambda: training_env("OBS", 0.32),
                              lambda: training_env("ACT", 0.16)])) as env:
        algo = learner("MlpPolicy", env, seed=11, device="cpu", n_steps=500, batch_size=100,
                       learning_rate=3e-4, normalize_advantage=False, stats_window_size=500,
                       rollout_buffer_class=TransferRolloutBuffer)
        algo.method = "weighted"
        if coefficient is not None:
            algo.consistency = coefficient
            algo.penalty_kind = kind
            algo.ramp_start = ramp_start
        log = io.StringIO()
        fields = ("timesteps", "obs_recent_return", "act_recent_return", "obs_weight", "act_weight")
        if ramp_start is not None:
            fields += ("lambda",)
        algo.weight_log = csv.DictWriter(log, fieldnames=fields)
        algo.learn(3000)
        return algo.policy, log.getvalue()


def verify_updates():
    torch.set_num_threads(1)
    original, log = short_run(TransferPPO)
    ramp, ramp_log = short_run(ConsistentPPO, 0.25, "mean", ramp_start=2000)
    rows = list(csv.reader(io.StringIO(ramp_log)))
    assert [row[:-1] for row in rows] == list(csv.reader(io.StringIO(log)))
    assert [float(row[-1]) for row in rows] == [0.0, 0.0, 0.25]
    assert not torch.equal(ramp.action_net.weight, original.action_net.weight)
    schedule = [consistency_coefficient(0.25, 700_000, 1_000_000, t)
                for t in range(1000, 1_000_001, 1000)]
    np.testing.assert_array_equal(schedule[:700], np.zeros(700))
    np.testing.assert_allclose(schedule[700:], np.arange(1, 301)/1200)
    np.testing.assert_allclose(np.mean(schedule), 0.037625)
    print("Matched pre-ramp rollouts; verified delayed schedule and equal-sum control")
    for kind in ("kl", "mean"):
        zero, unregularized = short_run(ConsistentPPO, 0.0, kind)
        assert unregularized == log
        for key, value in original.state_dict().items():
            torch.testing.assert_close(zero.state_dict()[key], value, rtol=0, atol=0)
        regularized, _ = short_run(ConsistentPPO, 0.05, kind)
        assert not torch.equal(regularized.action_net.weight, original.action_net.weight)
    print("Zero coefficient exactly matches baseline after 3000 steps; penalty changes actor")
    obs = torch.randn(64, 11)
    delta = torch.randn_like(obs) * OBS_JITTER
    a = original.get_distribution(obs).distribution
    b = original.get_distribution(obs + delta).distribution
    exact = kl_divergence(a, b).sum(-1)
    observed = local_kl(original, obs, delta)
    torch.testing.assert_close(observed, exact, atol=1e-7, rtol=1e-5)
    assert (observed > 0).all()
    assert not local_kl(original, obs, torch.zeros_like(obs)).any()
    original.zero_grad()
    observed.mean().backward()
    assert original.action_net.weight.grad.norm() > 0
    assert original.value_net.weight.grad is None
    print("Gaussian KL matches PyTorch; no direct gradient on critic")
    original.zero_grad(set_to_none=True)
    score = local_mean_square(original, obs, delta)
    torch.testing.assert_close(score, (a.mean - b.mean).square().sum(-1))
    score.mean().backward()
    assert original.action_net.weight.grad.norm() > 0
    assert original.value_net.weight.grad is None
    assert original.log_std.grad is None
    with torch.no_grad():
        original.log_std.add_(1)
        torch.testing.assert_close(local_mean_square(original, obs, delta), score, rtol=0, atol=0)
        assert not local_mean_square(original, obs, torch.zeros_like(obs)).any()
    print("Mean penalty is invariant to variance and has no gradient on log_std or critic")


def verify_slopes():
    with closing(make_env()) as flat, closing(make_env("UPHILL", 3)) as up, \
            closing(make_env("DOWNHILL", 3)) as down:
        g = np.linalg.norm(flat.unwrapped.model.opt.gravity)
        initial = flat.reset(seed=100)[0]
        for env, direction in [(up, -1), (down, 1)]:
            np.testing.assert_array_equal(initial, env.reset(seed=100)[0])
            gx, gy, gz = env.unwrapped.model.opt.gravity
            np.testing.assert_allclose(np.linalg.norm([gx, gy, gz]), g)
            np.testing.assert_allclose(np.rad2deg(np.arctan2(gx, -gz)), direction * 3)
            assert gy == 0
        forwards = [env.step(np.zeros(3))[4]["x_velocity"] for env in (up, flat, down)]
        assert forwards[0] < forwards[1] < forwards[2]
    print("Slope sign and gravity norm verified; initial state unchanged")


if __name__ == "__main__":
    verify_slopes()
    verify_updates()
