"""Check history alignment, actual PPO mixture multipliers, and baseline replay."""

import argparse
import csv
import io
import json
from contextlib import closing

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from audit_mean_consistency import decompose, verify_episodes
from evaluate_consistency import CONDITIONS, OUT as ARCHIVE, SEEDS, TRAIN_SEEDS, load_checkpoint
from evaluate_context import METHODS, OUT, archived_baseline, episodes
from evaluate_persistent_act import FOLLOWUP, SHIFTS, schedule
from hopper_env import make_env
from ppo_transfer import TransferPPO, TransferRolloutBuffer
from train_context import HISTORY, LAYOUTS, SEVERITIES, WithHistory, make_training


def check_window():
    for family in ("OBS", "ACT"):
        for mask in (False, True):
            with closing(make_env(family, SEVERITIES[family])) as env, \
                    closing(WithHistory(make_env(family, SEVERITIES[family]), mask)) as wrapped:
                for seed in (55, 323, 55):
                    obs, _ = env.reset(seed=seed)
                    full, _ = wrapped.reset(seed=seed)
                    old = [(np.zeros(3), obs)] * HISTORY
                    for i in range(10):
                        context = [(np.zeros(3), obs)] * HISTORY if mask else old
                        expected = np.concatenate([obs, *[v for pair in context for v in pair]])
                        np.testing.assert_array_equal(expected.astype(np.float32), full)
                        command = np.array([.1, .05*i, -.02*i], dtype=np.float32)
                        old = [(command, obs)] + old[:-1]
                        obs, r, term, trunc, _ = env.step(command)
                        full, reward, t, u, _ = wrapped.step(command)
                        assert (r, term, trunc) == (reward, t, u)
                        if term or trunc:
                            break
    print("Verified 53 inputs, issued commands before ACT noise, no clean OBS leak and fresh resets")


def check_mixture():
    assert LAYOUTS["mix"] == ("OBS", "ACT", "OBS", "ACT", "NONE")
    with closing(DummyVecEnv([lambda f=f: make_training(f, "mix") for f in LAYOUTS["mix"]])) as env:
        policy = TransferPPO("MlpPolicy", env, seed=11, device="cpu", n_steps=200, batch_size=100,
                             normalize_advantage=False, rollout_buffer_class=TransferRolloutBuffer)
        policy.method, policy.clean_mix = "weighted", True
        log = io.StringIO()
        fields = ["timesteps", "obs_recent_return", "act_recent_return", "obs_weight",
                  "act_weight", "clean_weight"]
        policy.weight_log = csv.DictWriter(log, fieldnames=fields)
        policy.learn(2000)
        assert policy.num_timesteps == 2000
        _, obs_r, act_r, obs_w, act_w, clean_w = map(float, log.getvalue().splitlines()[-1].split(","))
        assert clean_w == .2 and np.isclose(obs_w+act_w, .8)
        assert (obs_r-act_r)*(obs_w-act_w) <= 0
        mult = policy.rollout_buffer.actor_multipliers
        np.testing.assert_allclose(mult, [obs_w/.4, act_w/.4, obs_w/.4, act_w/.4, 1])
        np.testing.assert_allclose(mult.mean(), 1, atol=1e-6)
    print("Verified actual 400/400/200 rollouts and PPO multipliers")


def check_replay():
    baseline = archived_baseline()
    model = load_checkpoint("weighted", 11)
    for f, strength in CONDITIONS.items():
        original = [r for r in baseline if r["train_seed"] == 11 and r["family"] == f][:2]
        repeated = list(episodes(model, "weighted", f, strength, [r["eval_seed"] for r in original]))
        for x, y in zip(original, repeated):
            for key in ("episode_return", "steps", "applied_pushes"):
                assert x[key] == y[key]
    print("Reproduced 16 archived episodes across 8 conditions")


def verify_results():
    data = json.loads((OUT / "summary.json").read_text())["outcomes"]
    assert tuple(data) == METHODS
    verify_episodes(data, OUT, ARCHIVE, ("weighted",))
    decompose(data, OUT, ("history", "mix"))
    with (OUT / "episodes.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    for method in METHODS:
        for seed in TRAIN_SEEDS:
            batch = [row for row in rows if row["method"] == method and int(row["train_seed"]) == seed]
            complete = sum(r["family"] == "NONE" and int(r["steps"]) == 1000 for r in batch)
            survived = sum(int(r["steps"]) > schedule(int(r["eval_seed"]))[1]+FOLLOWUP
                           for r in batch if r["family"] == "RANDOM_PUSH")
            metrics = data[method]["metrics"]["by_seed"][str(seed)]
            assert metrics["complete"] == complete / len(SEEDS)
            assert metrics["survival"] == survived / len(SEEDS)
            raw = np.mean([float(r["episode_return"]) for r in batch if r["family"] in SHIFTS])
            np.testing.assert_allclose(raw, metrics["unseen"])
    print("Verified individual returns, completion rates, and survival at the matched follow-up")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_window()
    check_mixture()
    check_replay()
    if args.results:
        verify_results()
