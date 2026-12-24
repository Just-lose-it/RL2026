"""Slide-ready figures for Hopper validation ranks and retrospective diagnosis."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

from analyze_checkpoints import OUT, RULES, SEEDS, TESTS, read


INK, MUTED, PALE = "#142E49", "#48617B", "#DAE4EE"
BLUE, TEAL, AMBER = "#4E73A1", "#007B70", "#BD5326"
COLORS = [BLUE, AMBER, TEAL]
ARMS = ["A   等权 PPO", "B   动态加权 PPO", "C   等权 + 20% 正常环境", "D   动态加权 + 20% 正常环境"]
LABELS = ["最终模型", "正常回报", "噪声回报", "综合评分", "综合评分 + 完成率约束"]
FAMILIES = ["正常", "低摩擦", "增重", "增阻尼", "上坡", "下坡", "定时推撞", "随机推撞"]
PREDICTORS = {"clean":"正常回报", "obs":"观测噪声回报", "act":"动作噪声回报", "noise":"两类噪声平均回报",
              "average":"综合评分", "completion":"正常完成率", "constrained":"约束后的排序", "step":"训练步数"}
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","SimHei","DejaVu Sans"],
                     "text.color":INK, "axes.unicode_minus":False})


def canvas(title, subtitle):
    fig = plt.figure(figsize=(16,9))
    fig.text(.046,.906,title,weight="bold",fontsize=23)
    fig.text(.047,.837,subtitle,fontsize=13,color=MUTED)
    return fig


def finish(fig, name, caption):
    fig.text(.047,.052,caption,color=MUTED,fontsize=12)
    fig.savefig(OUT/name,dpi=130,facecolor="white")
    plt.close(fig)


def style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED,length=0,pad=8,labelsize=11.5)


def ranks():
    rows = [r for r in read(OUT/"correlation_by_run.csv") if r["target"]=="unseen"]
    fig = canvas("哪个验证指标与未见环境中的模型排名最一致？",
                 "各次训练分别计算 Spearman 秩相关。圆点表示单次训练，菱形表示有效训练的平均值。越靠右，排序越一致。")
    for j,(stage,title,color) in enumerate([("full","训练全程  ·  每次 20 个模型",BLUE),
                                            ("late","50 万步起  ·  每次 11 个模型",TEAL)]):
        ax = fig.add_axes([.186+j*.411,.17,.34,.56])
        style(ax)
        ax.set(xlim=(-1.04,1.04),ylim=(7.5,-.5),yticks=[],xticks=[-1,-.5,0,.5,1])
        ax.set_title(title,loc="left",pad=15,fontsize=15,weight="bold")
        ax.grid(axis="x",color=PALE)
        ax.axvline(0,color="#9FB2C5",lw=1.4)
        for i,(signal,name) in enumerate(PREDICTORS.items()):
            vals = [float(r["rho"]) for r in rows if r["window"]==stage and r["signal"]==signal and r["rho"]]
            if not j:
                ax.text(-.045,i,name,transform=ax.get_yaxis_transform(),va="center",ha="right",fontsize=12.5)
            if vals:
                avg = sum(vals)/len(vals)
                ax.plot([min(vals),max(vals)],[i,i],lw=1.6,color=PALE,zorder=1)
                ax.scatter(vals,[i+((k*5)%12-5.5)*.036 for k in range(len(vals))],color=color,
                           s=32,alpha=.65,linewidths=0,zorder=2)
                ax.scatter(avg,i,marker="D",s=83,color=INK,edgecolor="white",zorder=3)
                ax.text(1.035,i,f"{avg:.2f}",transform=ax.get_yaxis_transform(),va="center",
                        fontsize=13,color=INK,weight="bold")
            if i in (4,6):
                ax.axhline(i+.5,color=PALE,lw=1)
    finish(fig,"correlations.png","目标为低摩擦、增重、增阻尼及随机推撞的平均回报。并列值取平均秩，验证完成率恒定的训练不计入该项。")


def trajectories():
    rows = list(read(OUT/"models.csv"))
    cap = (int(max(float(r["unseen"]) for r in rows))//500+1)*500
    fig = canvas("继续训练，未见环境的回报会一直提高吗？",
                 "每条线对应一次训练，横轴为训练步数（万），纵轴为四类未见物理变化下的平均回报。菱形标出各自的最高点。")
    axes = fig.subplots(2,2)
    fig.subplots_adjust(left=.093,right=.965,top=.695,bottom=.15,wspace=.20,hspace=.52)
    for name,arm,ax in zip(ARMS,"ABCD",axes.flat):
        style(ax)
        ax.set_title(name,loc="left",pad=9,fontsize=13,weight="bold")
        ax.set(xlim=(3,102),ylim=(0,cap*1.02),xticks=[5,20,40,60,80,100])
        ax.yaxis.set_major_locator(MultipleLocator(1000 if cap>=3000 else 500))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y",color=PALE)
        ax.axvline(50,color="#9FB2C5",ls="--",lw=1)
        for s,c in zip(SEEDS,COLORS):
            run = [r for r in rows if r["arm"]==arm and int(r["seed"])==s]
            x = [int(r["step"])/10000 for r in run]
            y = [float(r["unseen"]) for r in run]
            ax.plot(x,y,marker="o",ms=3.3,lw=1.8,alpha=.93,color=c)
            k = y.index(max(y))
            ax.scatter(x[k],y[k],s=78,marker="D",c=c,edgecolor="white",zorder=3)
    icons = [Line2D([],[],marker="o",color=c,label=f"种子 {s}") for s,c in zip(SEEDS,COLORS)]
    fig.legend(handles=icons,ncol=3,loc="center left",bbox_to_anchor=(.039,.773),frameon=False,fontsize=12)
    finish(fig,"learning.png","虚线标出 50 万步。每个点由每类 60 个回合计算，测试成绩仅用于事后分析，训练时无法据此选模。")


def matrix():
    values = {(r["window"],r["left"],r["right"]):float(r["mean"]) for r in read(OUT/"cross_environment.csv")}
    fig = canvas("在一种环境里表现好的模型，在另一种环境里也排在前面吗？",
                 "每格为 12 次训练内 Spearman 秩相关的均值。绿色越深，两个环境的排序越接近。接近白色表示关联很弱。")
    cmap = LinearSegmentedColormap.from_list("rank",["#AE4826","#F6F9FB","#007B70"])
    for i,(stage,label) in enumerate([("full","训练全程"),("late","50 万步起")]):
        ax = fig.add_axes([.116+.468*i,.192,.365,.545])
        style(ax)
        ax.set_title(label,loc="left",fontsize=15,weight="bold",pad=13)
        arr = [[values[stage,x,y] for y in TESTS] for x in TESTS]
        ax.imshow(arr,cmap=cmap,vmin=-1,vmax=1,aspect="auto")
        ax.set(xticks=range(8),xticklabels=FAMILIES,yticks=range(8),yticklabels=FAMILIES)
        ax.tick_params(axis="x",labelsize=10.3)
        for j in range(8):
            for k in range(8):
                v = arr[j][k]
                ax.text(k,j,f"{v:.2f}",ha="center",va="center",fontsize=11.5,
                        color="white" if abs(v)>.56 else INK)
    finish(fig,"cross_environment.png","同一模型在每个环境下均测试 60 回合。这里比较的是测试环境之间的排序，不能单独据此推断训练扰动的因果作用。")


def gaps():
    rows = {r["rule"]:r for r in read(OUT/"oracle_summary.csv")}
    by_run = [r for r in read(OUT/"oracle_by_run.csv") if r["rule"]=="final"]
    best = float(rows["final"]["best_return"])
    fig = canvas("只用验证集选模型，离事后最高回报还有多远？",
                 "左图对每次训练分别取四类测试回报的最高值，再对 12 次训练取平均。右图展示这些最高点出现的时间。")
    left = fig.add_axes([.215,.19,.335,.515])
    right = fig.add_axes([.665,.19,.285,.515])
    style(left)
    style(right)
    left.set_title("各规则选中模型的平均回报",fontsize=15,loc="left",weight="bold",pad=20)
    right.set_title("事后最佳模型出现在哪一步？",fontsize=15,loc="left",weight="bold",pad=20)
    left.set(ylim=(5.5,-.5),yticks=range(6),yticklabels=LABELS+["事后最高回报"],xlim=(0,best*1.23))
    left.xaxis.set_major_locator(MultipleLocator(500))
    left.grid(axis="x",color=PALE)
    for i,v in enumerate([float(rows[k]["unseen"]) for k in RULES]+[best]):
        left.barh(i,v,color=([BLUE]*4+[TEAL,INK])[i],height=.5)
        left.text(v+30,i,f"{v:,.0f}",va="center",fontsize=13,weight="bold")
    right.set(xlim=(0,105),ylim=(len(by_run)-.4,-.6),xticks=[5,20,40,60,80,100],yticks=range(len(by_run)),
              yticklabels=[r["arm"]+"-"+r["seed"] for r in by_run])
    right.grid(axis="x",color=PALE)
    for i,r in enumerate(by_run):
        x = int(r["best_step"])/10000
        right.plot([0,x],[i,i],color=PALE,lw=2.2)
        right.scatter(x,i,s=58,color=TEAL,marker="D",zorder=3)
        if i in (2,5,8):
            right.axhline(i+.5,color=PALE,lw=1)
    right.set_xlabel("训练步数（万）",color=MUTED,labelpad=6,fontsize=11)
    finish(fig,"oracle.png","事后最高回报使用了物理测试成绩，只用于估计剩余差距。同一批回合选优和评分会高估该参照，另用两半种子交叉复核。")


if __name__=="__main__":
    ranks()
    trajectories()
    matrix()
    gaps()
