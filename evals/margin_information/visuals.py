"""Offline figures and interactive readout of the exact watt-grid placements."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .feeders import OUT
from .frontier import cost_at

NAVY="#153853"
BLUE="#4f708d"
GREEN="#007869"
RUST="#b44c22"
COLS=["#d6e4ea",GREEN,"#41629d","#8256a3",RUST]
TEXT=["零测点","一处","两处","三处","全网不足"]


def main():
    data=json.loads((OUT/"results.json").read_bytes())
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
                         "xtick.color":BLUE,"ytick.color":NAVY,"text.color":NAVY,"axes.labelcolor":NAVY})
    fig,a=plt.subplots(figsize=(10.9,4.8))
    fig.subplots_adjust(left=.13,right=.97,top=.77,bottom=.24)
    fig.text(.035,.91,"逼近接入边界时，何时需要加测？",fontsize=18,fontweight="bold")
    fig.text(.036,.823,"48 个场景  /  电压误差 ±2‰  /  各场景按自身的最大安全接入功率归一化",color=BLUE)
    xs=[.90,.95,.98,.99,.995,.999,1.]
    pos=np.arange(len(xs))
    base=np.zeros(len(xs))
    for k in [0,1,2,None]:
        num=np.array([sum(cost_at(r["levels"][4]["designs"],int(x*(r["end"]-1)))==k for r in data) for x in xs])
        idx=4 if k is None else k
        a.barh(pos,num,left=base,height=.78,color=COLS[idx],label=TEXT[idx])
        for j,n in enumerate(num):
            if n:
                a.text(base[j]+n/2,j,str(n),ha="center",va="center",fontsize=10,
                       color=NAVY if not k and k is not None else "white",weight="bold")
        base+=num
    a.set_yticks(pos,[f"{x*100:g}%" for x in xs])
    a.set(xlim=(0,48),xticks=[])
    a.tick_params(length=0,pad=9)
    a.invert_yaxis()
    a.legend(loc="upper center",bbox_to_anchor=(.50,-.06),frameon=False,ncol=4)
    fig.text(.038,.038,"数字为场景数。100% 指最后一个物理可行的整瓦请求。全网不足表示所有电压读数仍可混淆两种相反动作。",fontsize=10,color=BLUE)
    fig.savefig(OUT/"margin.png",dpi=185)
    plt.close(fig)

    fig,axes=plt.subplots(2,1,figsize=(10.6,4.7))
    fig.subplots_adjust(left=.07,right=.96,top=.83,bottom=.20,hspace=1.3)
    for a,name,title in zip(axes,["Urban_T31614","Rural_T58808"],["城市 T31614","乡村 T58808"]):
        r=next(r for r in data if r["name"]==name and r["style"]=="remote")
        seg=r["levels"][4]["steps"]
        end=r["end"]
        left=seg[1][0]-int(.27*(end-seg[1][0]))
        for (start,k),stop in zip(seg,[x[0] for x in seg[1:]]+[end]):
            xx=max(left,start)
            j=k if k is not None else 4
            a.barh([0],[stop-xx],left=[xx],height=.55,color=COLS[j])
            if k==2:
                a.annotate(f"两处 · {stop-start} W",xy=((xx+stop)/2,.26),xytext=(0,9),
                           textcoords="offset points",ha="center",fontsize=10,color=COLS[2])
            else:
                a.text((xx+stop)/2,0,TEXT[j],color=NAVY if k==0 else "white",ha="center",va="center",weight="bold")
        a.set(xlim=(left,end),ylim=(-.32,.63),xticks=[],yticks=[])
        for start,k in seg[1:]:
            a.text(start,-.47,f"{start/1000:.3f}",ha="right" if k==2 else ("left" if k is None else "center"),fontsize=10)
        a.text(end,-.47,f"{end/1000:.3f}",ha="left",fontsize=10,color=RUST)
        a.text(0,1.27,title+"   /   远端接入",transform=a.transAxes,fontsize=13,weight="bold")
    fig.text(.07,.04,"横轴为新增功率（kW），两行分别放大边界附近。最右端刻度是首次物理无解的整瓦请求。",color=BLUE,fontsize=10)
    fig.savefig(OUT/"steps.png",dpi=185)
    plt.close(fig)
    with (OUT/"precision.csv").open(encoding="utf-8-sig") as f:
        rows=[q for q in csv.DictReader(f) if q["name"]=="Urban_T31614" and
              q["style"]=="remote" and q["sensor"]=="v"]
    fig,a=plt.subplots(figsize=(10.6,3.25))
    fig.subplots_adjust(left=.065,right=.94,bottom=.24,top=.72)
    fig.text(.036,.885,"T31614 远端接入　 /　可容忍的电压误差半宽（‰）",size=15,weight="bold")
    xx=[int(q["reserve_W"]) for q in rows]+[1]
    for key,label,col,lw in [("all","全网",BLUE,6),("two","两处",GREEN,2.5),("one","一处",NAVY,2.4)]:
        yy=[float(q[key])*1000 for q in rows]
        a.step(xx,yy+[yy[-1]],where="post",lw=lw,c=col,label=label,alpha=.95 if key!="all" else .45)
    a.axhline(2,ls="--",lw=1.4,c=RUST)
    a.text(1680,2.12,"误差 2‰",color=RUST,ha="center")
    a.set(xticks=[1881,1500,1200,900,600,300,1],yticks=[1,2,3],ylim=(.5,3.6),
          xlim=(1890,-10),xlabel="功率裕量（W），向右接近物理边界")
    a.legend(frameon=False,ncol=3,loc="upper right")
    a.tick_params(length=0,pad=4)
    fig.savefig(OUT/"precision.png",dpi=185)
    plt.close(fig)
    template=Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    (OUT/"experiment.html").write_text(template.replace("__DATA__",json.dumps(data,separators=(",",":"))),encoding="utf8")


if __name__=="__main__":
    main()
