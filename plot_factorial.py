"""Figures for paired factorial returns and clean validation reliability."""

import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


OUT = Path("results/factorial")
INK = "#162E48"
COLORS = ["#506E99", "#C06028", "#007E74"]
LABELS = ["A   等权", "B   动态加权", "C   等权 + 20% 正常", "D   动态加权 + 20% 正常"]
SEEDS = ("11", "22", "33")
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC","SimHei","DejaVu Sans"],
                     "text.color": INK, "axes.unicode_minus": False})


def header(fig, title, extra):
    fig.text(.046, .903, title, weight="bold", fontsize=23)
    icons = [Line2D([], [], linestyle="", marker="o", color=c, ms=7, label=f"训练种子 {s}")
             for c, s in zip(COLORS, SEEDS)]
    icons.append(extra)
    fig.legend(handles=icons, ncol=4, loc="center left", bbox_to_anchor=(.037, .824),
               fontsize=12, handlelength=1.3, frameon=False)


def style(ax):
    ax.tick_params(length=0, pad=8, labelsize=11, colors="#415970")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)


def comparison():
    with (OUT / "by_seed.csv").open() as file:
        data = {(r["mode"], r["arm"], r["seed"]): float(r["unseen"]) for r in csv.DictReader(file)}
    fig, axes = plt.subplots(1, 2, figsize=(15, 8))
    fig.subplots_adjust(left=.203, right=.97, top=.693, bottom=.225, wspace=.13)
    header(fig, "加入正常训练环境和动态加权，能提高未见环境回报吗？",
           Line2D([], [], marker="D", color=INK, ls="", label="三个种子的均值", ms=8))
    cap = 500*np.ceil(max(data.values())/500)
    for j, (ax, mode, title) in enumerate(zip(axes, ("final", "selected"),
                                              ("训练满 100 万步", "按验证集选择模型"))):
        ax.set_title(title, fontsize=16, weight="bold", pad=15, loc="left")
        ax.set(xlim=(0, cap*1.17), ylim=(3.5, -.5), yticks=[], xticks=np.arange(0, cap+1, 500))
        ax.grid(axis="x", color="#D9E3ED")
        ax.axhline(1.5, color="#D2DCE6", lw=1)
        for i, arm in enumerate("ABCD"):
            values = [data[mode, arm, s] for s in SEEDS]
            if j == 0:
                ax.text(-.045, i, LABELS[i], transform=ax.get_yaxis_transform(), ha="right",
                        va="center", fontsize=13, weight="bold")
            ax.plot([min(values), max(values)], [i,i], color="#AAB9C6", lw=2)
            ax.scatter(values, [i-.10, i, i+.10], c=COLORS, s=68, zorder=3)
            ax.scatter(np.mean(values), i, c=INK, edgecolor="white", s=88, marker="D", zorder=4)
            ax.text(cap*1.15, i, f"{np.mean(values):,.0f}", va="center", ha="right",
                    fontsize=13, weight="bold")
        style(ax)
    fig.text(.047,.115,"横轴为低摩擦、躯干增重、阻尼增大和随机推撞的等权平均回报。每个模型每项测试 60 回合，所有组共用测试种子。",
             fontsize=11.5,color="#435B73")
    fig.text(.047,.06,"每次更新由 10 个环境各采 100 步。右图仅依据正常环境、观测噪声与动作噪声下的验证表现选择模型。",
             fontsize=11.5,color="#435B73")
    fig.savefig(OUT / "comparison.png", dpi=144)
    plt.close(fig)


def validation():
    picks = json.loads((OUT / "selected.json").read_text())
    with (OUT / "candidates.csv").open() as file:
        rows = list(csv.DictReader(file))
    fig, axes = plt.subplots(2,2,figsize=(15, 9))
    fig.subplots_adjust(left=.087, right=.953, top=.728, bottom=.158, wspace=.2, hspace=.58)
    header(fig,"正常环境下，哪些模型能稳定跑满 1,000 步？",
           Line2D([], [], marker="D", color=INK, ls="", label="入选的模型", ms=8))
    for i, (arm, ax) in enumerate(zip("ABCD", axes.flat)):
        ax.set_title(LABELS[i], loc="left", fontsize=14, weight="bold", pad=10)
        ax.axhline(90, color="#8292A2", lw=1.2, ls="--")
        for seed, color in zip(SEEDS, COLORS):
            group = [r for r in rows if r["arm"] == arm and r["seed"] == seed]
            x = [int(r["step"])/1e4 for r in group]
            y = [int(r["completed"])*5 for r in group]
            chosen = next(r for r in picks if r["arm"] == arm and str(r["seed"]) == seed)
            ax.plot(x, y, lw=1.7, color=color, marker="o", ms=3, alpha=.9)
            ax.scatter(chosen["step"]/1e4, chosen["completed"]*5, c=color, marker="D",
                       s=79, edgecolor="white", zorder=4)
        ax.set(ylim=(-6,106), yticks=[0,50,100], yticklabels=["0%","50%","100%"],
               xlim=(3,102), xticks=[5,20,40,60,80,100])
        ax.grid(axis="x", color="#DFE7EF")
        style(ax)
    fig.text(.046,.049,"横轴为训练步数（万）。每个点用 20 个固定验证种子计算完成率。虚线为 90% 门槛，若全程未达标则优先选完成率最高的模型。",
             fontsize=11.5, color="#435B73")
    fig.savefig(OUT / "validation.png", dpi=144)
    plt.close(fig)


def selection():
    with (OUT / "by_seed.csv").open() as file:
        rows = {(r["mode"], r["arm"], r["seed"]): r for r in csv.DictReader(file)}
    fig, axes = plt.subplots(1, 2, figsize=(15, 8))
    fig.subplots_adjust(left=.11, right=.928, top=.698, bottom=.215, wspace=.42)
    fig.text(.046, .903, "只看已知条件选模型，对哪些未见变化有帮助？", weight="bold", fontsize=23)
    fig.text(.046, .82, "对同一次训练，比较最后一步的模型和验证集选出的模型。四组均采用相同规则，选模时看不到物理测试成绩。",
             fontsize=13, color="#435B73")
    metrics = ("FRIC", "MASS", "DAMP", "RANDOM_PUSH")
    labels = ("低摩擦", "躯干增重", "增阻尼", "随机推撞")
    for ax, arms, title in zip(axes, ("ABCD", "A"), ("四组平均（12 次训练）", "只看等权 PPO（3 次训练，未混入正常环境）")):
        ax.set_title(title, fontsize=14, loc="left", pad=20, weight="bold")
        ax.set(xlim=(0,3100), ylim=(3.55,-.55), yticks=range(4), yticklabels=labels,
               xticks=range(0,3001,500))
        ax.grid(axis="x", color="#DFE7EF")
        style(ax)
        for i, metric in enumerate(metrics):
            x, y = [np.mean([float(rows[mode,a,s][metric]) for a in arms for s in SEEDS])
                    for mode in ("final", "selected")]
            ax.plot([x,y], [i,i], color="#B0C2D2", lw=4, solid_capstyle="round")
            for v, offset, color, marker in [(x,.23,COLORS[0],"o"), (y,-.23,COLORS[2],"D")]:
                ax.scatter(v, i, c=color, marker=marker, s=85, edgecolor="white", zorder=3)
                ax.text(v, i+offset, f"{v:,.0f}", ha="center", va="center", fontsize=11, color=color)
            ax.text(1.028, i, f"{y-x:+,.0f}", transform=ax.get_yaxis_transform(), weight="bold",
                    color=COLORS[2] if y >= x else COLORS[1], fontsize=14, va="center")
    icons = [Line2D([], [], marker=m, color=c, ls="", label=t, ms=8)
             for c,m,t in [(COLORS[0],"o","最终模型"),(COLORS[2],"D","验证集选出的模型")]]
    fig.legend(handles=icons, ncol=2, loc="center left", bbox_to_anchor=(.037,.1),
               frameon=False, handlelength=1.2, fontsize=12)
    fig.text(.39,.09,"横轴为平均回报，右侧数字是选模前后的差值（按未舍入回报计算）。", fontsize=12, color="#435B73")
    fig.savefig(OUT / "selection.png", dpi=144)
    plt.close(fig)


if __name__ == "__main__":
    comparison()
    validation()
    selection()
