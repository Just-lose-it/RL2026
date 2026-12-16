"""Plot the per-seed paired DYN return for uniform vs weighted PPO runs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, nargs="?",
                        default=Path("results/ppo_transfer/summary.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/ppo_transfer/paired_dyn.png"))
    args = parser.parse_args()

    report = json.loads(args.summary.read_text(encoding="utf-8"))
    seeds = [pair["train_seed"] for pair in report["pairs"]]
    uniform = [pair["uniform"]["metrics"]["DYN"] for pair in report["pairs"]]
    weighted = [pair["weighted"]["metrics"]["DYN"] for pair in report["pairs"]]

    fig, ax = plt.subplots(figsize=(5.6, 4.4), layout="constrained")
    for seed, u, w in zip(seeds, uniform, weighted):
        ax.plot([0, 1], [u, w], "o-", label=f"seed {seed}")
    ax.set_xticks([0, 1], ["Uniform", "Weighted"])
    ax.set_ylabel("Mean DYN return (held-out)")
    ax.set_title("Paired DYN return across training seeds")
    ax.legend(title="Training seed")
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
