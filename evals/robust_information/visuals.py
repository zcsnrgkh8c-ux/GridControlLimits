"""Static report panels and an offline conditional-interval explorer."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .summary import load,OUT,key
from .counterexample import point

NAVY="#143953"
GRAY="#4d6b80"
GREEN="#00786a"
CLAY="#b4421b"


def setup():
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
                         "xtick.color":GRAY,"ytick.color":NAVY,"text.color":NAVY,"axes.labelcolor":NAVY})


def draw():
    setup()
    cases=load("primary")
    fig,ax=plt.subplots(figsize=(10.8,4.6))
    fig.subplots_adjust(left=.067,right=.97,top=.76,bottom=.17)
    fig.text(.03,.89,"同样的负荷波动和仪表误差，容量损失差多少？",size=17,weight="bold")
    fig.text(.03,.80,"60 个留出场景  /  负荷 ±5%  /  固定一个电压测点，误差 ±2‰  /  纵轴为损失率（%）",color=GRAY)
    def group(q):
        return 2 if q["eta_lo"]>0 else int(q["eta_hi"]>0)
    points=sorted(cases,key=lambda q:(group(q),q["eta_hi"]))
    for k,(text,color) in enumerate(zip(["零损失","上下界未闭合","确认有损失"],[GREEN,GRAY,CLAY])):
        idx=[j for j,r in enumerate(points) if group(r)==k]
        ax.axvspan(min(idx)-.5,max(idx)+.5,color=color,alpha=.052)
        xs=np.array(idx)
        lo=np.array([points[j]["eta_lo"] for j in idx])*100
        hi=np.array([points[j]["eta_hi"] for j in idx])*100
        ax.vlines(xs,lo,hi,color=color,lw=2)
        ax.scatter(xs,hi,s=19,color=color,zorder=4)
        ax.scatter(xs,lo,s=19,color=color,zorder=4)
        ax.text(np.mean(xs),11.6,f"{text} · {len(idx)}",color=color,weight="bold",ha="center")
    ax.set(xlim=(-.7,60),ylim=(-.6,13),xticks=[],yticks=[0,3,6,9,12])
    ax.grid(axis="y",alpha=.16)
    ax.tick_params(length=0,pad=8)
    fig.text(.033,.055,"每条竖线是一组损失率界，两端点重合时显示为一个点。按结论和上界排序，横轴不表示时间。",color=GRAY,fontsize=10)
    fig.savefig(OUT/"intervals.png",dpi=180)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10.7,3.7))
    fig.subplots_adjust(left=.07,right=.97,top=.76,bottom=.23,wspace=.22)
    for j,z in enumerate([90.,91.8]):
        ax=axes[j]
        u=np.arange(71)/1000
        y=[point(z,r)["eta"]*100 for r in u]
        ax.plot(100*u,y,color=[CLAY,GREEN][j],lw=2.8)
        ax.set(xlim=(0,7),xticks=[0,1,2,3,4,5,6,7],xlabel="负荷波动半宽（%）")
        ax.set_title("平衡状态每相基荷 "+f"{z*230/1000:.3f} kW",loc="left",pad=8,fontsize=12)
        ax.grid(axis="y",alpha=.22)
        ax.tick_params(length=0,pad=6)
    fig.text(.03,.923,"两组算例的容量损失率（%）",size=15,weight="bold")
    fig.savefig(OUT/"opposite.png",dpi=180)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(10.6,3.9))
    fig.subplots_adjust(left=.20,right=.97,top=.74,bottom=.21)
    subset=sorted(cases,key=lambda r:r["eta_lo"],reverse=True)[:5]
    for j,(lab,c,lo,hi) in enumerate([("设计窗",GRAY,"design_lo","design_hi"),
                                     ("留出窗",CLAY,"eta_lo","eta_hi")]):
        xx=[100*r[lo] for r in subset]
        yy=[100*r[hi] for r in subset]
        pos=np.arange(5)+(j-.5)*.27
        ax.hlines(pos,xx,yy,lw=3,color=c)
        ax.scatter(xx,pos,color=c,s=30,label=lab,zorder=4)
        ax.scatter(yy,pos,color=c,s=30,zorder=4)
    ax.set_yticks(range(5),[q["feeder"].split("_")[1]+("  远端" if q["style"]=="remote" else "  首端")+f'  ·  {q["first"]} h' for q in subset])
    ax.invert_yaxis()
    ax.set(xlim=(-.2,13.25),xlabel="损失率（%）")
    ax.tick_params(length=0,pad=6)
    ax.legend(loc="lower right",frameon=False)
    ax.grid(axis="x",alpha=.19)
    fig.text(.032,.89,"留出窗损失率下界最高的五个场景",size=16,weight="bold")
    fig.text(.032,.793,"左侧列出台区、接入位置和留出窗起始小时。示例按结果选取。",color=GRAY,fontsize=10)
    fig.savefig(OUT/"transfer.png",dpi=180)
    plt.close(fig)

    results={key(r):r for r in load("bounds")+load("projected")}
    rows=[]
    for q in cases:
        start=key(q)[:3]
        def record(r):
            return [r[c] for c in ("eta_lo","eta_hi","full_lo","full_hi","info_lo","info_hi")]
        arr=[record(results[(*start,mode,e,rho)]) for mode in ("none","one","all")
             for e in (.0005,.002,.005) for rho in (0.,.01,.05,.1)]
        rows.append(dict(q,choices=arr))
    rows.sort(key=lambda r:r["eta_lo"],reverse=True)
    html=Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    (OUT/"experiment.html").write_text(html.replace("__DATA__",json.dumps(rows,allow_nan=False)),encoding="utf-8")


if __name__=="__main__":
    draw()
