"""Plot paired Hopper returns and keep the history masking check separate."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def main():
    root = Path("results/context")
    report = json.loads((root / "summary.json").read_text())
    results = report["outcomes"]
    ink = "#122D49"
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC",
                                             "SimHei", "DejaVu Sans"], "text.color": ink})
    methods = ["weighted", "history", "mix"]
    colors = ["#486485", "#087D76", "#C1672D"]
    names = ["原加权 PPO", "增加 3 步历史", "加入 20% 无扰动训练"]
    fig = plt.figure(figsize=(15, 8))
    fig.text(.05, .89, "加入历史信息或正常训练环境，能提高跨环境回报吗？",
             fontsize=24, weight="bold")
    legend = [Patch(color=c, label=l) for c, l in zip(colors, names)]
    fig.legend(handles=legend, loc="center left", bbox_to_anchor=(.043, .813),
               frameon=False, ncol=3, fontsize=13, handlelength=1.4)
    left = fig.add_axes([.07, .236, .298, .44])
    right = fig.add_axes([.447, .236, .506, .44])
    left.set_title("平均回报", fontsize=16, loc="left", pad=19, weight="bold")
    right.set_title("四类物理变化下的回报", fontsize=16, loc="left", pad=19, weight="bold")
    for i, (m, color) in enumerate(zip(methods, colors)):
        cells = results[m]
        for ax, values in ((left, [cells["NONE"]["return"], cells["metrics"]["unseen"]]),
                           (right, [cells[f]["return"] for f in report["mean_over"]])):
            bars = ax.bar(np.arange(len(values)) + (i-1)*.257, values, .232, color=color)
            ax.bar_label(bars, labels=[f"{v:,.0f}" for v in values], fontsize=10.5, padding=5)
    ymax = 500 * np.ceil(1.11 * max(ax.dataLim.ymax for ax in (left, right)) / 500)
    for ax, labels in ((left, ["无扰动", "四类平均"]),
                       (right, ["低摩擦", "躯干增重", "阻尼增大", "随机推撞"])):
        ax.set(ylim=(0, ymax), xticks=range(len(labels)), xticklabels=labels)
        ax.margins(x=.04)
        ax.grid(axis="y", color="#DCE4EC")
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0, pad=9, labelsize=12, colors=ink)
        ax.tick_params(axis="y", length=0, labelsize=10, colors="#577088")
        ax.spines[:].set_visible(False)
    fig.text(.05, .113, "三组均使用加权 PPO，训练 100 万步。每组 3 个训练种子，每种测试条件各 180 回合。四类平均按环境等权计算。",
             color="#3C5770", fontsize=11.5)
    fig.text(.05, .061, "历史组额外输入过去 3 步的观测与动作指令。混合组从正常环境、观测噪声、动作噪声中分别采样 20%、40%、40%。",
             color="#3C5770", fontsize=11.5)
    fig.savefig(root / "comparison.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
