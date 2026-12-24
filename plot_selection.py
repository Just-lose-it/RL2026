"""Slide-size figures for five checkpoint rules on the same twelve training runs."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle


OUT = Path("results/selection")
RULES = ["final", "clean", "noise", "average", "constrained"]
LABELS = ["最终模型", "只看正常回报", "只看噪声回报", "综合评分", "综合评分 + 完成率约束"]
INK, MUTED, TEAL, BLUE = "#162E48", "#465F76", "#007C71", "#6888AC"
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                     "text.color":INK, "axes.unicode_minus":False})


def read(name):
    with (OUT/name).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def canvas(title):
    fig = plt.figure(figsize=(16,9))
    fig.text(.055,.895,title,weight="bold",fontsize=24)
    return fig


def overview():
    rows = {(r["batch"],r["rule"]): r for r in read("summary.csv") if r["arm"] == "all"}
    fig = canvas("哪种选模方式能让 Hopper 在未见环境中获得更高回报？")
    fig.legend(handles=[Patch(color=BLUE,label="原测试集"), Patch(color=TEAL,label="新初始种子复测")],
               ncol=2, loc="center left", bbox_to_anchor=(.046,.819), frameon=False,
               fontsize=13,handlelength=1.25)
    fig.text(.55,.807,"每种规则均在相同的 12 次训练中各选一个模型",color=MUTED,fontsize=13)
    for k,(metric,title,cap) in enumerate([("unseen","四类物理变化下的平均回报",1900),
                                         ("clean_success","正常环境跑满 1,000 步的比例",1.0)]):
        ax = fig.add_axes([.227 if not k else .646,.218,.355 if not k else .305,.476])
        ax.set_title(title, loc="left",pad=16,fontsize=15,weight="bold")
        ax.set(xlim=(0,cap),ylim=(4.5,-.5),xticks=[],yticks=[])
        ax.spines[:].set_visible(False)
        for i,rule in enumerate(RULES):
            if not k:
                ax.text(-.045,i,LABELS[i],va="center",ha="right",weight="bold",fontsize=13,
                        transform=ax.get_yaxis_transform())
            for offset,color,batch in [(-.166,BLUE,"original"),(.166,TEAL,"fresh")]:
                value = float(rows[batch,rule][metric])
                ax.barh(i+offset,value,height=.267,color=color)
                ax.text(value+.014*cap,i+offset,f"{value:,.0f}" if not k else f"{value:.1%}",
                        fontsize=12,weight="bold",va="center",color=color)
    fig.text(.055,.129,"物理变化包括低摩擦、躯干增重、关节阻尼增大和随机推撞。每批每个模型每项测试 60 回合。",fontsize=13,color=MUTED)
    fig.text(.055,.072,"复测只更换测试初始种子和随机推撞时刻。每组仍只有三个训练种子，无法据此确认哪种规则稳定领先。",fontsize=12,color=MUTED)
    fig.savefig(OUT/"comparison.png",dpi=130)
    plt.close(fig)


def changes():
    picks = {(r["arm"]+r["seed"], r["rule"]): int(r["step"])//10000 for r in read("picks.csv")}
    runs = sorted(set(k[0] for k in picks))
    changed = [k for k in runs if picks[k,"average"] != picks[k,"constrained"]]
    fig = canvas(f"加入完成率约束后，12 次训练中只有 {len(changed)} 次换了模型")
    fig.text(.055,.81,"格内数字是选中模型的训练步数（万）。每列对应一次训练，底部两行的橙色格标出两种规则的分歧。",fontsize=13,color=MUTED)
    ax = fig.add_axes([.222,.254,.73,.448])
    ax.set(xlim=(0,12),ylim=(5,0))
    ax.axis("off")
    for j,run in enumerate(runs):
        ax.text(j+.5,-.33,run[0]+"-"+run[1:],ha="center",va="center",fontsize=12,weight="bold")
        for i,rule in enumerate(RULES):
            if not j:
                ax.text(-.23,i+.5,LABELS[i],ha="right",va="center",fontsize=13,weight="bold")
            highlight = run in changed and i>=3
            shade = "#FBE2CC" if highlight else ("#ECF3F8" if j//3%2==0 else "#E3F2F0")
            ax.add_patch(Rectangle((j+.025,i+.038),.95,.924,facecolor=shade,lw=0))
            ax.text(j+.5,i+.5,str(picks[run,rule]),ha="center",va="center",fontsize=14,
                    color="#A14315" if highlight else INK,weight="bold" if highlight else "normal")
    fig.text(.055,.159,"A、B 仅在观测和动作噪声下训练，C、D 混入 20% 正常环境。A、C 等权，B、D 动态加权。",fontsize=12.5,color=MUTED)
    fig.text(.055,.09,"A-22 全程未达 90% 门槛，按最高完成率选模。C-11 在 70 万步时有 18 / 20 回合跑满，刚好达标。",fontsize=13,color=INK,weight="bold")
    fig.savefig(OUT/"picks.png",dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    overview()
    changes()
