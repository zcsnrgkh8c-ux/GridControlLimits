"""Static charts and a standalone critical-error explorer."""
import json
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .network import OUT

NAVY="#143953"
TEAL="#007968"
ORANGE="#b34c21"
SLATE="#54718a"
NAMES=["星形","双侧支","平衡分叉","长共段","扫帚形","串接","链形","紧凑星形"]


def main():
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
                         "xtick.color":SLATE,"ytick.color":NAVY,"text.color":NAVY,"axes.labelcolor":NAVY})
    data=json.loads((OUT/"results.json").read_bytes())
    with (OUT/"sweep.csv").open(encoding="utf-8-sig") as f:
        table=[{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    fig,a=plt.subplots(figsize=(10.5,5.4))
    fig.subplots_adjust(left=.13,right=.945,top=.82,bottom=.15)
    fig.text(.035,.925,"相同误差下，哪些网络能靠电压完成选相？",fontweight="bold",fontsize=17)
    fig.text(.036,.86,"9 母线，12 kW 接入，无相间耦合。横轴是可容忍的误差半宽，单位为千分之一标幺值。",color=SLATE)
    a.axvline(2,color=ORANGE,lw=1.5,linestyle=(0,(3,2)),zorder=1)
    a.text(2.09,7.53,"实验误差 2‰",color=ORANGE,fontsize=10)
    for i,q in enumerate(data["records"][:8]):
        y=7-i
        m=max(q["single_exact"])*1000
        low,high=[q[k]["critical_all"]*1000 for k in ["outer","center"]]
        a.plot([m,low],[y,y],color="#b7cdd3",lw=1.9,zorder=2)
        a.plot([low,high],[y,y],solid_capstyle="butt",color=NAVY,lw=8,zorder=3,
               label="全网临界值的上下界" if i==0 else None)
        a.scatter(m,y,s=76,c=TEAL,zorder=4,label="最佳单测点临界值" if i==0 else None)
        a.text(7.36,y,["双点","双点","双点","单点","单点","单点","单点","全网不足"][i],
               va="center",color=ORANGE if i==7 else NAVY,fontsize=11)
    a.set(xlim=(-.06,8.32),ylim=(-.45,7.99),yticks=range(8),yticklabels=NAMES[::-1],xticks=range(8))
    a.tick_params(length=0,pad=7)
    a.grid(axis="x",color="#e0e8e9",lw=.7)
    a.legend(loc="lower center",bbox_to_anchor=(.49,-.245),ncol=2,frameon=False)
    fig.savefig(OUT/"radial.png",dpi=190)
    plt.close(fig)

    fig,a=plt.subplots(figsize=(10.5,4.75))
    fig.subplots_adjust(left=.084,right=.96,top=.78,bottom=.22)
    x=np.array([r["R_mohm"] for r in table])
    fig.text(.035,.91,"负荷波动推迟了单测点开始够用的时刻",fontweight="bold",fontsize=16)
    fig.text(.036,.825,"最佳单测点临界误差（‰）  ·  星形干线电阻（mΩ）",color=SLATE)
    for k,label,c,ls in [("nominal","交流中心",SLATE,"--"),("linear","一阶中心","#a78035",":"),
                         ("single","交流含波动",TEAL,"-"),("linear_box","一阶含波动","#8b73a2","-.")]:
        y=np.array([r[k]*1000 for r in table])
        a.plot(x,y,c=c,ls=ls,label=label,lw=2.3)
        a.scatter(np.mean(data["crossings"][k]),2,c=c,s=55,zorder=5)
    a.axhline(2,color=ORANGE,lw=1.2)
    a.text(10.07,2.02,"误差边界",color=ORANGE,fontsize=10)
    a.axvspan(11.88091,13.29842,color="#f8e9db",alpha=.75)
    a.text(12.58,1.57,"忽略波动会少配一个测点",ha="center",color=ORANGE,fontsize=10)
    a.set(xlim=(10,15.5),ylim=(1.49,2.58),xticks=np.arange(10,15.6,.5))
    a.grid(axis="y",color="#e0e8e9")
    a.tick_params(length=0,pad=6)
    a.legend(loc="lower center",bbox_to_anchor=(.5,-.38),ncol=4,frameon=False)
    fig.savefig(OUT/"transition.png",dpi=190)
    plt.close(fig)
    template=OUT.parents[1]/"evals"/"radial_information"/"explorer.html"
    series=[]
    for i,q in enumerate(data["records"]):
        series.append(dict(name=NAMES[i%8]+(" · 有互阻抗" if i>=8 else " · 无互阻抗"),
                           lo=q["outer"]["budget_curve"],hi=q["center"]["budget_curve"],
                           one=max(q["single_exact"]) if i<8 else None,
                           t=q["tree"],meters=q["outer"]["sites"],cuts=q["outer"]["on_sites"]))
    payload=json.dumps([series,table],ensure_ascii=False,allow_nan=False)
    (OUT/"experiment.html").write_text(template.read_text(encoding="utf-8").replace("__PAYLOAD__",payload),
                                       encoding="utf-8")


if __name__=="__main__":
    main()
