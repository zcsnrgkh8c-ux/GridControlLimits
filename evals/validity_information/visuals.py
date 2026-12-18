"""Figures and offline replay viewer."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import load,OUT
from .cases import true_readings

TEAL="#00776b"
NAVY="#143953"
ORANGE="#b34521"
GRAY="#506f83"


def main():
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
                         "xtick.color":GRAY,"ytick.color":NAVY,"text.color":NAVY,"axes.labelcolor":NAVY})
    audit=load("refined")
    replay=load("replay")
    clocks=load("joint")
    a=load("alerts")
    metrics=[r for r in a if r["replay"]=="0" and r["horizon"]==3]
    fig,ax=plt.subplots(figsize=(10.9,4.4))
    fig.subplots_adjust(left=.185,right=.95,top=.75,bottom=.22)
    fig.text(.03,.88,"规则、测点与物理容量，哪一项先失效？",fontsize=18,weight="bold")
    fig.text(.03,.79,"32 个预设控制方案  /  三种漂移同时发生  /  24 步条件压力试验",color=GRAY)
    colors=[TEAL,"#b9cbd0",ORANGE]
    labels=["可覆盖 24 步","未决","24 步内失效"]
    for j,k in enumerate(["rule","sensor","physical"]):
        good=sum(r[k+"_lo"]>24 for r in clocks)
        bad=sum(r[k+"_hi"]<=24 for r in clocks)
        left=0
        for n,v in enumerate([good,32-good-bad,bad]):
            ax.barh(j,v,left=left,height=.68,color=colors[n],label=labels[n] if not j else None)
            ax.text(left+v*.5,j,str(v),va="center",ha="center",color=NAVY if n==1 else "white",weight="bold")
            left+=v
    ax.set_yticks([0,1,2],["冻结原规则","原表允许换规则","完全知道状态"])
    ax.set(xticks=[],xlim=(0,32))
    ax.invert_yaxis()
    ax.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.5,-.04))
    fig.text(.032,.046,"相同的合计数可能对应不同失效时刻。预设漂移速率只用于压力试验，不能当作真实运行寿命。",fontsize=10,color=GRAY)
    fig.savefig(OUT/"lifetime.png",dpi=185)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(10.8,4.4))
    fig.subplots_adjust(left=.135,right=.92,top=.72,bottom=.21)
    fig.text(.03,.88,"能提前发现一部分失效，代价是频繁误报",fontsize=17,weight="bold")
    fig.text(.03,.785,"未来 3 小时  /  41 个可预警事件窗与 54 个无事件窗  /  同一支三相电压表",color=GRAY)
    for j,(key,n,label,c) in enumerate([("hit",41,"事件窗提前命中率",TEAL),("clean_alarm",54,"无事件窗至少一次误报",ORANGE)]):
        v=np.array([m[key]/n*100 for m in metrics])
        ypos=np.arange(4)+(j-.5)*.35
        ax.barh(ypos,v,height=.29,color=c,label=label)
        for y,s in zip(ypos,v):
            ax.text(s+1,y,f"{s:.1f}%",va="center",fontsize=10)
    ax.set(xlim=(0,103),xticks=[])
    ax.set_yticks(range(4),["偏离历史","偏离额定","相邻突变","连续偏离"])
    ax.invert_yaxis()
    ax.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.03))
    fig.text(.03,.044,"每窗只看第一次失效之前。开窗首小时已失效的 1 个窗口无提前预警机会。",fontsize=10,color=GRAY)
    fig.savefig(OUT/"warning.png",dpi=185)
    plt.close(fig)

    w=load("histories")[0]
    fig,axes=plt.subplots(3,1,figsize=(10.7,4.6),sharex=True)
    fig.subplots_adjust(left=.10,right=.95,top=.73,bottom=.16,hspace=.22)
    fig.text(.03,.90,"T60276 的两段历史可产生连续 10 小时相同的读数",fontsize=16,weight="bold")
    fig.text(.03,.81,"纵轴为相对额定值的偏差（‰）。实线为两段真实负荷回放下的模拟电压，阴影是共同读数范围。",color=GRAY)
    xs=np.arange(1,11)
    def seq(start):
        return (true_readings(next(r for r in replay if r["net"]==w["net"] and r["style"]==w["style"] and r["first"]==start))[:10]-1)*1000
    x,y=seq(w["left"]),seq(w["right"])
    for j,ax in enumerate(axes):
        ax.fill_between(xs,np.maximum(x[:,j],y[:,j])-1,np.minimum(x[:,j],y[:,j])+1,color="#dae8e9")
        ax.plot(xs,x[:,j],color=ORANGE,lw=1.5,marker=".",label="121–130 h")
        ax.plot(xs,y[:,j],color=TEAL,lw=1.5,marker=".",label="49–58 h")
        ax.set_ylabel("ABC"[j]+" 相",rotation=0,labelpad=14)
        ax.set_yticks([[-5,-4],[-10,-8],[-4,-2]][j])
        ax.set_ylim(min(x[:,j].min(),y[:,j].min())-1.1,max(x[:,j].max(),y[:,j].max())+1.1)
        ax.set_xticks(xs)
        ax.tick_params(length=0)
        ax.grid(axis="y",alpha=.15)
    axes[-1].set_xlabel("窗口内小时")
    axes[0].legend(ncol=2,frameon=False,loc="lower right",bbox_to_anchor=(1,1))
    fig.savefig(OUT/"history.png",dpi=185)
    plt.close(fig)

    data=[]
    for r,t in zip(audit,replay,strict=True):
        c=next(x for x in clocks if (x["net"],x["style"])==(r["net"],r["style"]))
        data.append(dict(a=r,b=t,c=c))
    view=Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    (OUT/"experiment.html").write_text(view.replace("__DATA__",json.dumps(data,allow_nan=False)),encoding="utf8")


if __name__=="__main__":
    main()
