"""Presentation figure for the completed consistency experiment."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def plot(folder):
    report = json.loads((folder / "summary.json").read_text())
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC",
                                             "SimHei", "DejaVu Sans"],
                         "text.color": "#192F46", "axes.unicode_minus": False})
    methods = ["weighted", "kl0.005", "kl0.05"]
    stats = [report["outcomes"][method]["metrics"] for method in methods]
    x = np.arange(3)
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.7))
    fig.subplots_adjust(left=.06, right=.97, top=.705, bottom=.25, wspace=.29)
    fig.text(.039, .89, "减小观测噪声引起的动作变化，能提高未知环境的回报吗？",
             weight="bold", fontsize=23)
    colors = ["#536C99", "#B85A27", "#188276"]
    legend = [Line2D([], [], color=color, marker="o", ms=5, lw=1.4, label=f"训练种子 {seed}")
              for color, seed in zip(colors, report["train_seeds"])]
    legend.append(Line2D([], [], color="#18334A", marker="D", ls="", label="三个种子的均值"))
    fig.legend(handles=legend, ncol=4, loc="center left", bbox_to_anchor=(.031, .807),
               frameon=False, fontsize=11)
    panels = [("kl", "动作分布的 KL 散度", ".3f"),
              ("action_change", "执行动作的变化量", ".3f"),
              ("unseen", "四类物理变化下的回报", ",.0f")]
    for ax, (metric, title, fmt) in zip(axes, panels):
        values = np.array([[s["by_seed"][str(seed)][metric] for s in stats]
                           for seed in report["train_seeds"]])
        for row, color in zip(values, colors):
            ax.plot(x, row, color=color, alpha=.83, marker="o", markersize=5, linewidth=1.5)
        means = values.mean(axis=0)
        ax.scatter(x, means, s=54, marker="D", color="#18334A", edgecolor="white", zorder=4)
        for i, val in enumerate(means):
            ax.text(i, -.175, "均值 " + format(val, fmt), transform=ax.get_xaxis_transform(),
                    ha="center", weight="bold", fontsize=11)
        ax.set_title(title, fontsize=15, pad=15, loc="left", weight="bold")
        ax.set(xlim=(-.28, 2.28), ylim=(0, values.max()*1.16),
               xticks=x, xticklabels=["原加权 PPO", "λ = 0.005", "λ = 0.05"])
        ax.tick_params(axis="both", length=0, pad=7, labelsize=10, colors="#324A62")
        ax.grid(axis="y", color="#DAE3ED")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    fig.text(.04, .095, f"前两图用同一组 {report['probe_size']:,} 个观测，在各维加入标准差为 0.05 的独立高斯噪声。"
             "动作变化量为裁剪后确定性动作之间的平均欧氏距离。", fontsize=11, color="#455A72")
    fig.text(.04, .045, "右图对低摩擦、负载增加、阻尼增大和随机推撞等权平均，每个模型在每个条件下测试 60 回合。"
             "三组均训练 100 万步。", fontsize=11, color="#455A72")
    fig.savefig(folder / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path("results/consistency"))
