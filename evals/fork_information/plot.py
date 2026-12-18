"""The measured phase-voltage order flips twice relative to the resolution band."""
import csv,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .network import OUT,POINTS,ERR

def main():
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"font.size":10})
    with (OUT/"sweep.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    def field(k):
        return np.array([float(s[k]) for s in rows])
    left,zero,right=np.array(json.loads((OUT/"findings.json").read_bytes())["roots"])*1000
    r=field("r")*1000
    gap=field("gap")*1000
    fig,(a,b)=plt.subplots(2,1,figsize=(10.5,6.6),sharex=True,gridspec_kw=dict(hspace=.28))
    fig.subplots_adjust(left=.116,right=.956,top=.787,bottom=.15)
    fig.text(.036,.92,"同一个接入点，两个可辨区间",weight="bold",color="#193751",fontsize=18)
    fig.text(.037,.864,"三母线交流模型    /    负荷未知相序    /    每相电压幅值误差 ±0.002 pu    /    电源内阻 25 mΩ",color="#405875")
    for ax in (a,b):
        ax.axvspan(left,right,color="#fff1df",zorder=0)
        ax.grid(axis="y",color="#dfe6e7",lw=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5,colors="#42586a")
        for x in [left,right]:
            ax.axvline(x,color="#bc752c",lw=1,ls="--")
    a.plot(r,gap,color="#24537b",lw=2.6)
    a.axhline(0,lw=.65,color="#6c7c8c")
    for y in (-4,4):
        a.axhline(y,color="#ad6a22",lw=.95,ls=":")
    a.set(ylim=(-8,8),yticks=[-8,-4,0,4,8],ylabel="重相减轻相\n电压差（千分之一 pu）")
    a.scatter([left,zero,right],[4,0,-4],s=38,c="#24537b",zorder=4)
    a.text(10.2,-3.2,"重相电压更高",ha="center",color="#17476a",weight="bold")
    a.text(67.35,2.4,"重相电压更低",ha="center",color="#17476a",weight="bold")
    a.annotate("完全抵消  38.135 mΩ",(zero,0),xytext=(29,-6.6),color="#71471c",arrowprops=dict(arrowstyle="-",color="#71471c"))
    a.text(39,5.26,"存在三种状态共用的带噪读数",color="#8c5119",ha="center",weight="bold")
    base=field("none")/1000
    full=field("full")/1000
    b.plot(r,full,color="#255778",ls="--",lw=2.3)
    b.plot(r,base,color="#92a1a9",ls=":",lw=1.5)
    for lo,hi,line in [(5,left,full),(left,right,base),(right,75,full)]:
        xs=np.r_[lo,r[(r>lo)&(r<hi)],hi]
        b.plot(xs,np.interp(xs,r,line),color="#00806b",lw=3.3)
    for x in (left,right):
        b.scatter([x,x], [np.interp(x,r,base),np.interp(x,r,full)],c=["#00806b","white"],edgecolors="#00806b",zorder=4)
        b.text(x,17.45,f"{x:.3f}",ha="center",va="center",color="#8d511b")
    b.axhline(12,lw=1,ls=":",color="#657587")
    b.text(6,12.43,"12 kW 请求",color="#42586a")
    b.text(38,13.74,"分叉点测一位即可达到满信息容量",color="#24537b",ha="center")
    b.text(38,8.25,"只测末端 L 时，最多保证约 6.5 kW",ha="center",color="#006657",weight="bold")
    b.set(xlim=(4.35,75.65),xticks=[5,10,20,30,40,50,60,70,75],ylim=(4,18.7),yticks=[4,8,12,16],
          xlabel="接入支路每相电阻 R（mΩ）",ylabel="可保证的新增功率（kW）")
    fig.text(.04,.038,"绿色实线为 L 端最优一位保证容量。橙色阴影内，即使传回 L 端全部三相电压幅值也不能保证接入 12 kW。",fontsize=9,color="#42586a")
    fig.savefig(OUT/"fork.png",dpi=135)

if __name__=="__main__":
    main()
