"""Make a presentation figure from the saved timing experiment."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


def plot(root):
    data = json.loads((root / "summary.json").read_text(encoding="utf-8"))["outcomes"]
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC",
                                             "SimHei", "DejaVu Sans"],
                         "text.color": "#152C40", "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), gridspec_kw={"width_ratios": [1.05, 1]})
    fig.subplots_adjust(left=.11, right=.975, top=.735, bottom=.19, wspace=.37)
    fig.text(.04, .9, "持续几步的动作偏差，能让 Hopper 更抗推吗？", fontsize=23, weight="bold")
    colors = {"iid": "#255692", "persistent": "#CC602D"}
    fig.legend(handles=[Patch(color=color, label=label) for color, label in
                        zip(colors.values(), ("原加权 PPO", "加权 PPO + 持续动作偏差"))],
               loc="center left", bbox_to_anchor=(.035, .826), frameon=False, ncol=2,
               fontsize=12, handlelength=1.3)
    panels = [
        ("各环境的平均回报", ["NONE", "FRIC", "MASS", "DAMP", "RANDOM_PUSH"],
         ["无扰动", "低摩擦", "负载增加", "阻尼增大", "随机推撞"]),
        ("改变推撞节奏后的平均回报", ["PUSH", "RANDOM_FIRST", "RANDOM_GAPS", "RANDOM_PUSH"],
         ["完全固定", "仅首推随机", "仅间隔随机", "两者都随机"]),
    ]
    for ax, (title, families, labels) in zip(axes, panels):
        y = np.arange(len(labels))
        xmax = max(data[m][f]["return"] for f in families for m in colors)
        for i, (m, color) in enumerate(colors.items()):
            values = [data[m][f]["return"] for f in families]
            bars = ax.barh(y + (i - .5)*.32, values, .285, color=color)
            ax.bar_label(bars, labels=[f"{v:,.0f}" for v in values], padding=5, fontsize=11)
        ax.set(yticks=y, yticklabels=labels, xlim=(0, xmax*1.21), ylim=(len(y)-.5, -.5))
        ax.set_title(title, loc="left", pad=13, fontsize=15, weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=11, pad=9, colors="#203950")
        ax.tick_params(axis="x", length=0, labelsize=9, colors="#53687C")
        ax.grid(axis="x", color="#E1E7EE")
        ax.set_axisbelow(True)
    fig.text(.04, .081, "每组 3 个训练种子，每种条件各 180 回合。推撞冲量固定为 17 N·s。"
             "左右两图的横轴刻度不同。", fontsize=11, color="#41576A")
    fig.text(.04, .035, "固定时第 50 步首推，此后每隔 100 步推一次。随机时首推在第 30–70 步，"
             "间隔为 70–130 步。", fontsize=11, color="#41576A")
    fig.savefig(root / "comparison.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path("results/persistent_act"))
