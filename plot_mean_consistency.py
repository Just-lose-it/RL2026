"""Compare local responses and paired physical test returns across the six groups."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def main():
    root = Path("results/mean_consistency")
    report = json.loads((root / "summary.json").read_text())
    cells = report["outcomes"]
    seeds = report["train_seeds"]
    methods = ["uniform", "weighted", "kl0.005", "kl0.05", "mean0.025", "mean0.25"]
    labels = ["等权 PPO", "原加权 PPO", "KL  0.005", "KL  0.05", "均值  0.025", "均值  0.25"]
    ink = "#122C48"
    blue, orange, teal = "#386798", "#B05325", "#10786A"
    colors = ["#63748A", blue, orange, orange, teal, teal]
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC",
                                             "SimHei", "DejaVu Sans"], "text.color": ink})
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 7.6))
    fig.subplots_adjust(left=.13, right=.976, wspace=.20, bottom=.20, top=.70)
    fig.text(.035, .885, "直接约束动作均值，能让 Hopper 更适应环境变化吗？",
             fontsize=23, weight="bold")
    fig.text(.036, .807, "对照组和正则组都只用观测噪声与动作噪声训练。四个正则组均沿用加权 PPO。", fontsize=12)
    legend = [Line2D([], [], marker="o", color=blue, ms=6, ls="", label="单个训练种子"),
              Line2D([], [], marker="D", color=ink, ms=7, ls="", label="三个种子的均值")]
    fig.legend(handles=legend, loc="center right", bbox_to_anchor=(.975, .82),
               fontsize=11, ncol=2, frameon=False, handlelength=.9)
    panels = [("action_change", "观测加噪后的动作变化", ".3f"),
              ("clean", "无扰动回报", ",.0f"), ("unseen", "四类物理变化的平均回报", ",.0f")]
    for j, (ax, (key, title, fmt)) in enumerate(zip(axes, panels)):
        values = np.array([[cells[m]["NONE"]["by_seed"][str(s)]["return"] if key == "clean"
                            else cells[m]["metrics"]["by_seed"][str(s)][key]
                            for s in seeds] for m in methods])
        xmax = values.max()*1.06
        ax.set(xlim=(0, xmax*1.24), ylim=(5.52, -.55))
        ax.axvline(values[1].mean(), linestyle=(0, (3, 3)), color="#8EA8BF", lw=1.2)
        for i, (row, color) in enumerate(zip(values, colors)):
            ax.plot([row.min(), row.max()], [i, i], color=color, alpha=.55, lw=2)
            ax.scatter(row, [i]*len(row), color=color, s=40, zorder=3)
            ax.scatter(row.mean(), i, marker="D", s=70, facecolor=ink, edgecolor="white", zorder=4)
            ax.text(xmax*1.22, i, format(row.mean(), fmt), ha="right", va="center",
                    color=ink, fontsize=12, weight="bold")
            if j == 0:
                ax.text(-.055, i, labels[i], transform=ax.get_yaxis_transform(), va="center",
                        ha="right", color=color, fontsize=12, weight="bold")
        for y in (1.5, 3.5):
            ax.axhline(y, color="#DCE5ED", lw=1)
        ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=12)
        ticks = ([0, .04, .08, .12], [0, 1000, 2000, 3000], [0, 500, 1000, 1500, 2000])[j]
        ax.set_xticks(ticks, [format(t, fmt) for t in ticks])
        ax.set_yticks([])
        ax.tick_params(axis="x", colors="#456078", labelsize=10, length=0)
        ax.spines[:].set_visible(False)
    fig.text(.035, .087, "虚线标出原加权 PPO 的均值。动作变化按相同的 1,974 个观测计算，数值越小，"
             "表示执行动作对小幅观测噪声越不敏感。", color="#435B73", fontsize=11)
    fig.text(.035, .038, "四种变化包括低摩擦、躯干负载增加、关节阻尼增大和随机推撞。每个模型在每种条件下评估 60 回合。"
             "正则组名称中的数字为损失系数。", color="#435B73", fontsize=11)
    fig.savefig(root / "comparison.png", dpi=144)
    plt.close(fig)


if __name__ == "__main__":
    main()
