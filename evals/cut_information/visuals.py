"""Build two report figures and the offline experiment viewer from measured data."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .model import OUT

NAVY="#153853"
TEAL="#007568"
RUST="#b74820"
BLUE="#55738d"


def plot():
    data=json.loads((OUT/"results.json").read_bytes())
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
                         "xtick.color":BLUE,"ytick.color":NAVY,"text.color":NAVY,"axes.labelcolor":NAVY})
    row=data["shared"][-1]
    fig,(a,b)=plt.subplots(1,2,figsize=(11.6,4.9))
    fig.subplots_adjust(left=.055,right=.97,bottom=.17,top=.77,wspace=.24)
    fig.text(.02,.913,"热限数量相同，测点需求也会不同",fontsize=18,fontweight="bold")
    a.set_title("独立选相　·　每区各一条热限",loc="left",fontweight="bold",fontsize=13,pad=16)
    b.set_title("统一选相　·　128 母线，只有一条热限",loc="left",fontweight="bold",fontsize=13,pad=16)
    for i,n in enumerate((33,65,129)):
        pts=[q for q in data["local"] if q["n"]==n]
        for k in range(1,9):
            assert set(q["sites"] for q in pts if q["k"]==k)=={k}
        a.bar(np.arange(1,9)+.235*(i-1),range(1,9),width=.20,color=[TEAL,NAVY,"#87b6b4"][i],
              label=f"{n} 母线")
    a.legend(frameon=False,loc="upper left",fontsize=10)
    a.set(xticks=range(1,9),yticks=range(0,9,2),ylim=(0,8.4),xlabel="独立受限区域数")
    x=np.array([q["g"] for q in row["gaps"]])
    y=np.array([q["meters"] for q in row["gaps"]])
    b.axvspan(0,30,color="#f9e7de")
    b.plot(x,y,color=NAVY,lw=1.7)
    b.scatter(x,y,color=np.where(x<31,RUST,TEAL),s=23,zorder=3)
    b.text(2,6,"宽波动下存在\n无安全相的状态",fontsize=10,color=RUST)
    b.annotate("票差 ≥ 43\n最少 21 个测点",xy=(43,21),xytext=(43,45),color=TEAL,
               ha="center",arrowprops=dict(arrowstyle="->",color=TEAL))
    b.set(xticks=[1,11,21,31,43,53,63],yticks=[0,10,21,33,43,53,63],ylim=(0,66),xlim=(0,65),
          xlabel="两类支路对的最小数量差（票差）")
    for ax in (a,b):
        ax.grid(axis="y",color="#e3eaea",lw=.75)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=5)
    fig.text(.02,.025,"纵轴均为最少测点数。左图量测支路电流，右图量测母线电压。右图全线适用于窄波动，绿点同时适用于宽波动。",
             color=BLUE,fontsize=10)
    fig.savefig(OUT/"cuts.png",dpi=185)
    plt.close(fig)

    fig,(a,b)=plt.subplots(1,2,figsize=(11.6,4.3))
    fig.subplots_adjust(left=.07,right=.965,bottom=.18,top=.82,wspace=.26)
    h=np.arange(64)
    current=np.array(row["curve_A"])
    a.plot(h,current,c=TEAL,label="统一接 A",lw=2.5)
    a.plot(h,current[::-1],c=NAVY,label="统一接 B",lw=2.5)
    a.axhline(row["limit_A"],ls="--",lw=1.4,c=RUST,label="热限")
    a.set(xticks=[0,10,20,31.5,43,53,63],xlabel="63 对中 U 端 A 相重载的对数")
    a.set_title("动作后受限干线电流（A）",loc="left",fontweight="bold",pad=15)
    a.legend(frameon=False,loc="upper center",ncol=3,bbox_to_anchor=(.5,1.02),fontsize=9)
    a.set_ylim(74.60,75.08)
    ms=np.array([q["k"] for q in data["shared"]])
    amps=np.array([q["amp_half_A"] for q in data["shared"]])
    b.plot(ms,amps,lw=1.5,c=BLUE)
    b.scatter(ms,amps,c=np.where(amps>1,TEAL,RUST),s=45,zorder=4)
    b.axhline(1,ls="--",c=RUST)
    b.set(xscale="log",yscale="log",xlabel="对称支路对数",ylim=(.18,23))
    b.set_xticks([1,3,5,9,15,31,63],["1","3","5","9","15","31","63"])
    b.set_yticks([.25,.5,1,2,4,8,16],["0.25","0.5","1","2","4","8","16"])
    b.set_title("支路电流可容忍的误差半宽（A）",loc="left",fontweight="bold",pad=15)
    b.text(1.1,.52,"±1 A 表计",color=RUST)
    b.annotate("17 对时已不足",xy=(17,amps[6]),xytext=(10,4.),color=RUST,
               arrowprops=dict(arrowstyle="->",color=RUST))
    for ax in (a,b):
        ax.tick_params(which="both",length=0,pad=5)
        ax.grid(axis="y",color="#e3eaea")
        ax.set_axisbelow(True)
    fig.savefig(OUT/"loss.png",dpi=185)
    plt.close(fig)
    fig,a=plt.subplots(figsize=(10.8,2.34))
    fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
    a.axis("off")
    a.set(xlim=(-.6,10.2),ylim=(-1.2,1.2))
    a.plot([0,4],[0,0],color=BLUE,lw=3)
    for y,col in ((.76,RUST),(-.76,BLUE)):
        a.plot([4,5.4,6.5],[0,y,y],color=col,lw=3)
    for j,y,label in ((0,0,"0"),(2,0,"1"),(4,0,"2"),(6.5,.76,"U"),(6.5,-.76,"W")):
        a.scatter(j,y,s=900,color=TEAL if label=="U" else NAVY,zorder=4)
        a.text(j,y,label,ha="center",va="center",color="white",fontsize=16,weight="bold",zorder=5)
    a.text(0,.47,"源端",ha="center",fontsize=14)
    a.text(2,-.53,"两种状态的上游复电流相同",ha="center",color=BLUE,fontsize=14)
    a.text(4,.47,"分叉",ha="center",fontsize=14)
    a.text(5.85,.36,"52 A 热限",color=RUST,ha="center",weight="bold",fontsize=13)
    a.text(7,.76,"测 A 相，新增 6 kW",va="center",color=TEAL,fontsize=15,weight="bold")
    a.text(7,-.76,"等阻抗的对照支路",va="center",color=BLUE,fontsize=15)
    a.annotate("",(7.5,.44),(7.5,-.44),arrowprops=dict(arrowstyle="<->",lw=2,color=NAVY))
    a.text(7.75,0,"互换基荷",va="center",fontsize=13)
    fig.savefig(OUT/"fork.png",dpi=180)
    plt.close(fig)
    html=Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    payload={key:data[key] for key in ("shared","witness")}
    (OUT/"experiment.html").write_text(html.replace("__DATA__",json.dumps(payload,allow_nan=False)),
                                        encoding="utf-8")


if __name__=="__main__":
    plot()
