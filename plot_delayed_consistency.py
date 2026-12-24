"""Compare delayed and constant action-mean penalties with paired seed results."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    folder = Path("results/delayed_consistency")
    report = json.loads((folder / "summary.json").read_text())
    cells = report["outcomes"]
    labels = ["原加权 PPO", "全程 0.25", "全程 0.037625", "延迟递增"]
    colors = ["#315C8E", "#788699", "#BE7123", "#007E71"]
    methods = ["weighted", "mean0.25", "mean0.037625", "ramp"]
    ink = "#172E49"
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC",
                                             "SimHei", "DejaVu Sans"], "text.color": ink})
    fig = plt.figure(figsize=(14.8, 7.8))
    fig.text(.05, .886, "训练到 70 万步再加正则，能保住控制能力吗？",
             fontsize=25, weight="bold")
    fig.text(.05, .805, "四组均使用加权 PPO。每次更新采集 500 步观测噪声和 500 步动作噪声，训练共 100 万步。",
             fontsize=13, color="#465F78")
    schedule = fig.add_axes([.082, .265, .278, .405])
    x = np.arange(1001)/10
    coefs = [0*x, 0*x+.25, 0*x+.037625, np.maximum(0, x-70)/120]
    for i in (0, 1, 2, 3):
        schedule.plot(x, coefs[i], color=colors[i], lw=2.7, ls="--" if i == 3 else "-")
    schedule.axvline(70, ls=":", color="#7D8995")
    schedule.text(67, .16, "第 70 万步", ha="right", fontsize=11, color=ink)
    schedule.set(xlim=(0, 100), ylim=(-.012, .27), xticks=[0, 25, 50, 70, 100],
                 yticks=[0, .037625, .1, .15, .2, .25],
                 yticklabels=["0", "0.037625", "0.10", "0.15", "0.20", "0.25"])
    schedule.set_xlabel("训练步数（万）", labelpad=8, fontsize=11, color="#40546B")
    schedule.set_title("动作均值正则系数", loc="left", pad=15, fontsize=15, weight="bold")
    for j, title in enumerate(("无扰动回报", "四类物理变化平均回报")):
        ax = fig.add_axes([.49+.256*j, .265, .213, .405])
        vals = np.array([[(cells[m]["metrics"]["by_seed"][str(s)]["unseen"] if j
                           else cells[m]["NONE"]["by_seed"][str(s)]["return"])
                          for s in report["train_seeds"]] for m in methods])
        end = np.ceil(vals.max() / 500) * 500
        for i, row in enumerate(vals):
            if not j:
                ax.text(-.045, i, labels[i], transform=ax.get_yaxis_transform(), va="center",
                        color=colors[i], weight="bold", fontsize=12, ha="right")
            ax.plot([min(row), max(row)], [i, i], lw=2, color=colors[i], alpha=.6)
            ax.scatter(row, [i]*3, color=colors[i], s=47, zorder=3)
            ax.scatter(row.mean(), i, color=ink, s=86, marker="D", edgecolor="white", zorder=4)
            ax.text(end*1.265, i, f"{row.mean():,.0f}", ha="right", va="center",
                    fontsize=12, color=ink, weight="bold")
        ax.set(xlim=(0, end*1.29), ylim=(3.52, -.52), yticks=[],
               xticks=np.arange(0, end+1, 500 if end <= 2500 else 1000))
        ax.set_title(title, loc="left", pad=15, fontsize=15, weight="bold")
    for ax in fig.axes:
        ax.tick_params(axis="both", length=0, pad=7, labelsize=10, colors="#415871")
        ax.grid(axis="x", color="#E3E8EE")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    fig.text(.05, .117, "绿色虚线从第 701 次更新起线性递增，最终达到 0.25。橙色组保持固定系数，两组的系数累计值相同。",
             fontsize=11.5, color="#435B73")
    fig.text(.05, .062, "圆点为单个训练种子，菱形和数字为三个种子的均值。低摩擦、增负载、增阻尼和随机推撞各测 60 回合，四类等权。",
             fontsize=11.5, color="#435B73")
    fig.savefig(folder / "comparison.png", dpi=144)
    plt.close(fig)


if __name__ == "__main__":
    main()
