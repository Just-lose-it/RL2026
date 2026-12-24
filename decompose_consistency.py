"""Decompose the observed KL difference into mean-response and variance terms."""

import json
from statistics import mean

import torch

from evaluate_consistency import METHODS, OUT, TRAIN_SEEDS, load_checkpoint, shared_probes


@torch.no_grad()
def response(policy, obs, delta):
    a = policy.get_distribution(obs).distribution.mean
    b = policy.get_distribution(obs + delta).distribution.mean
    return (a - b).square().mean(0).double(), policy.log_std.double().exp().square()


def kl(numerator, variance):
    return 0.5 * (numerator / variance).sum().item()


def main():
    report = json.loads((OUT / "summary.json").read_text())["outcomes"]
    obs, delta = map(torch.from_numpy, shared_probes())
    data = {}
    for method in METHODS[2:]:
        pairs = []
        for seed in TRAIN_SEEDS:
            n0, v0 = response(load_checkpoint("weighted", seed).policy, obs, delta)
            n1, v1 = response(load_checkpoint(method, seed).policy, obs, delta)
            k00, k01 = kl(n0, v0), kl(n0, v1)
            k10, k11 = kl(n1, v0), kl(n1, v1)
            for m, k in (("weighted", k00), (method, k11)):
                assert abs(k - report[m]["metrics"]["by_seed"][str(seed)]["kl"]) < 1e-6
            # Average both orders of replacing numerator and denominator.
            pairs.append({"seed": seed, "delta": k11-k00,
                          "mean_response": ((k10-k00) + (k11-k01)) / 2,
                          "variance": ((k01-k00) + (k11-k10)) / 2})
        avg = {k: mean(row[k] for row in pairs) for k in ("delta", "mean_response", "variance")}
        assert abs(avg["delta"] - avg["mean_response"] - avg["variance"]) < 1e-9
        data[method] = {"average": avg, "pairs": pairs}
        print(method, avg)
    (OUT / "decomposition.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
