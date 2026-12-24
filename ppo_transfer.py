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
from hopper_env import PerturbedHopper, make_env


TRAIN_FAMILIES = ("OBS", "ACT")
TEST_FAMILIES = ("NONE", "OBS", "ACT", "DYN")
STEPS_PER_ENV = 500
RETURN_WINDOW = 20
TEMPERATURE = 1_000.0
AVG_WEIGHT = 0.2
HOLD_CHANCE = 0.1
HOLD_LENGTH = 5
OBS_JITTER = 0.05


def consistency_coefficient(peak, start, end, step):
    """Use the rollout end time. The update ending at start still has zero penalty."""
    if start is None:
        return peak
    return peak * min(1.0, max(0.0, (step - start) / (end - start)))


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
    def set_domain_weights(self):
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
        layout = getattr(self, "rollout_layout", None)
        if layout is None:
            layout = (("OBS", "ACT", "OBS", "ACT", "NONE")
                      if getattr(self, "clean_mix", False) else TRAIN_FAMILIES)
        if len(layout) != self.n_envs or layout.count("OBS") != layout.count("ACT"):
            raise ValueError("Expected equal numbers of OBS and ACT slots")
        # Each noisy slot keeps its original multiplier. A clean slot has
        # multiplier one, giving it exactly its sampling share of the loss.
        factors = {"OBS": 2*weights[0], "ACT": 2*weights[1], "NONE": 1.0}
        self.rollout_buffer.actor_multipliers = np.array([factors[f] for f in layout], dtype=np.float32)
        row = {
            "timesteps": self.num_timesteps, "obs_recent_return": means[0],
            "act_recent_return": means[1], "obs_weight": weights[0], "act_weight": weights[1],
        }
        if getattr(self, "ramp_start", None) is not None:
            row["lambda"] = self.current_coefficient
        if "NONE" in layout or hasattr(self, "rollout_layout"):
            clean = layout.count("NONE") / len(layout)
            row.update(obs_weight=(1-clean)*weights[0], act_weight=(1-clean)*weights[1],
                       clean_weight=clean)
        self.weight_log.writerow(row)
        # Positive scaling commutes with PPO's min of the two surrogate terms.
        # Entropy, value targets, and critic loss use the original balanced data.

    def train(self):
        self.set_domain_weights()
        super().train()

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["weight_log"]


def local_kl(policy, obs, delta):
    """KL before action clipping for SB3's state-independent diagonal Gaussian."""
    mu = policy.get_distribution(obs).distribution.mean
    neighbor = policy.get_distribution(obs + delta).distribution.mean
    return 0.5 * ((mu - neighbor) / policy.log_std.exp()).square().sum(-1)


def local_mean_square(policy, obs, delta):
    """Squared Euclidean distance of the two pre-clipping action means."""
    mu = policy.get_distribution(obs).distribution.mean
    neighbor = policy.get_distribution(obs + delta).distribution.mean
    return (mu - neighbor).square().sum(-1)


class ConsistentPPO(TransferPPO):
    """Same Hopper update as TransferPPO, with a local penalty per minibatch."""

    penalty_kind = "kl"
    ramp_start = None

    def train(self):
        self.current_coefficient = consistency_coefficient(
            self.consistency, self.ramp_start, self._total_timesteps, self.num_timesteps)
        if self.ramp_start is not None and self.num_timesteps <= self.ramp_start:
            return super().train()
        if (self.normalize_advantage or self.target_kl is not None or self.clip_range_vf
                or self.use_sde or self.ent_coef != 0):
            raise ValueError("This update only supports the Hopper transfer configuration")
        self.set_domain_weights()
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        # The extra noise draws must not change the random stream for PPO actions.
        rng = torch.Generator(device=self.device).manual_seed(self.seed + self.num_timesteps)
        penalties = []
        penalty_fn = {"kl": local_kl, "mean": local_mean_square}[self.penalty_kind]
        for _ in range(self.n_epochs):
            for batch in self.rollout_buffer.get(self.batch_size):
                obs = batch.observations
                values, logp, _ = self.policy.evaluate_actions(obs, batch.actions)
                ratio = (logp - batch.old_log_prob).exp()
                actor = -torch.minimum(batch.advantages * ratio,
                                       batch.advantages * ratio.clamp(1-clip, 1+clip)).mean()
                critic = torch.nn.functional.mse_loss(values.flatten(), batch.returns)
                delta = torch.randn(obs.shape, generator=rng, device=self.device) * OBS_JITTER
                penalty = penalty_fn(self.policy, obs, delta).mean()
                loss = actor + self.vf_coef * critic + self.current_coefficient * penalty
                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
                penalties.append(penalty.item())
            self._n_updates += 1
        self.logger.record(f"train/local_{self.penalty_kind}", np.mean(penalties))
        self.logger.record("train/consistency_coefficient", self.current_coefficient)
        self.logger.record("train/std", self.policy.log_std.exp().mean().item())
        self.logger.record("train/n_updates", self._n_updates)


class PersistentActionHopper(PerturbedHopper):
    """Training only. Keep the ACT marginal, occasionally reuse a draw for five steps."""

    def __init__(self, severity):
        # Apply the offset here, leaving the underlying ACT noise disabled.
        super().__init__("ACT", 0.0)
        self.sigma = severity
        self._schedule = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._schedule = np.random.default_rng(np.random.SeedSequence([seed, 2]))
        self._remaining = 0
        return super().reset(seed=seed, options=options)

    def step(self, action):
        # Consume a draw every step to keep the innovation stream aligned with ACT.
        draw = float(self._noise.normal(0, self.sigma))
        if not self._remaining:
            self._offset = draw
            self._remaining = HOLD_LENGTH if self._schedule.random() < HOLD_CHANCE else 1
        self._remaining -= 1
        return super().step(np.asarray(action) + self._offset)


def training_env(family, severity, persistent_act=False):
    env = (PersistentActionHopper(severity) if persistent_act and family == "ACT"
           else make_env(family, severity))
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
    parser.add_argument("--persistent-act", action="store_true",
                        help="Occasionally keep a training ACT offset for five steps")
    parser.add_argument("--consistency", type=float, help="Coefficient of the local penalty")
    parser.add_argument("--penalty", choices=("kl", "mean"), default="kl")
    parser.add_argument("--ramp-start", type=int, help="Keep PPO unchanged through this step, then ramp linearly")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--eval-seed", type=int, default=30_000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.penalty == "mean" and args.consistency is None:
        parser.error("--penalty mean requires --consistency")
    if args.consistency is not None and (not np.isfinite(args.consistency)
                                        or args.consistency < 0 or args.persistent_act):
        parser.error("Use a finite nonnegative coefficient without persistent ACT")
    rollout_steps = STEPS_PER_ENV * len(TRAIN_FAMILIES)
    if args.ramp_start is not None and (args.consistency is None or
            not 0 <= args.ramp_start < args.steps or args.ramp_start % rollout_steps):
        parser.error("--ramp-start needs --consistency and a rollout boundary before training ends")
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
    if args.persistent_act:
        run["persistent_act"] = {"block_probability": HOLD_CHANCE, "block_length": HOLD_LENGTH}
    if args.consistency is not None:
        run["consistency"] = {"lambda": args.consistency, "jitter_std": OBS_JITTER}
        if args.penalty == "mean":
            run["consistency"]["penalty"] = "mean"
        if args.ramp_start is not None:
            run["consistency"]["ramp_start"] = args.ramp_start
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    factories = [lambda family=family: training_env(family, severities[family], args.persistent_act)
                 for family in TRAIN_FAMILIES]
    with closing(DummyVecEnv(factories)) as env:
        learner = TransferPPO if args.consistency is None else ConsistentPPO
        policy = learner(
            "MlpPolicy", env, seed=args.seed, device="cpu", verbose=1,
            n_steps=STEPS_PER_ENV, batch_size=100, learning_rate=3e-4,
            rollout_buffer_class=TransferRolloutBuffer, normalize_advantage=False,
            stats_window_size=500,
        )
        policy.method = args.method
        if args.consistency is not None:
            policy.consistency = args.consistency
            policy.penalty_kind = args.penalty
            policy.ramp_start = args.ramp_start
        with (args.output / "weights.csv").open("w", newline="", encoding="utf-8") as file:
            columns = ("timesteps", "obs_recent_return", "act_recent_return", "obs_weight", "act_weight")
            if args.ramp_start is not None:
                columns += ("lambda",)
            policy.weight_log = csv.DictWriter(file, fieldnames=columns)
            policy.weight_log.writeheader()
            policy.learn(args.steps, log_interval=100)
        policy.save(args.output / "policy.zip")
    write_episodes(policy, severities, args.eval_seed, args.episodes, args.output / "episodes.csv")


if __name__ == "__main__":
    main()
