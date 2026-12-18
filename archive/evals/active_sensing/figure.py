"""Read-only visualization of the frozen active-sensing results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .grids import OUT
from evals.phase_jepa.data import read


def configure():
    plt.rcParams["font.sans-serif"]=["Microsoft YaHei","SimHei","Noto Sans CJK SC","Arial Unicode MS","DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"]=False
    plt.rcParams["figure.dpi"]=140


def save(fig,name):
    fig.savefig(OUT/name,dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def main():
    configure()
    r=read(OUT/"fresh_risk_results.json")
    colors=["#93a6b8","#b8c4ce","#b8c4ce","#b8c4ce","#9db6c9","#9db6c9","#23857a","#d39b38"]
    names=["no_bit_local","best_fixed_local","random_local","spread_local","active_local","risk_local","risk_guard","oracle"]
    labels=["0 bit","校准固定相","随机","最大分散","容量优先","风险选相","风险+拦截","oracle上界"]
    values=[r["methods"][n]["served_kw"] for n in names]
    fig,axes=plt.subplots(3,1,figsize=(10.5,12.5),gridspec_kw=dict(height_ratios=[1,1,1.15],hspace=.48))
    ax=axes[0]
    bars=ax.bar(labels,values,color=colors)
    for bar,value in zip(bars,values):
        ax.text(bar.get_x()+bar.get_width()/2,value+1.2,f"{value:.1f}",ha="center",fontsize=9)
    ax.set_ylabel("最终复核后安全容量 / kW")
    ax.set_ylim(0,275)
    ax.set_title("A. 潮流复核后的平均容量",loc="left",fontweight="bold")
    ax.grid(axis="y",alpha=.15)

    ax=axes[1]
    compare=["no_bit_local","best_fixed_local","active_local","risk_local","risk_guard"]
    labels2=["0 bit","最佳固定相","容量优先","风险选相","风险+拦截"]
    x=np.arange(len(compare)); width=.25
    error=[100*r["methods"][n]["error"] for n in compare]
    wrong=[100*r["methods"][n]["wrong_share"] for n in compare]
    over=[r["methods"][n]["constraint_leaks"]["line_thermal"]["pct"] for n in compare]
    ax.bar(x-width,error,width,label="总误判率 %",color="#3c7eaa")
    ax.bar(x,wrong,width,label="误纳比例 %",color="#b04a4a")
    ax.bar(x+width,over,width,label="热限误放率 %",color="#d39b38")
    ax.set_xticks(x,labels2); ax.set_title("B. 整体错误与热限风险",loc="left",fontweight="bold")
    ax.legend(ncol=3,fontsize=9,loc="upper left"); ax.grid(axis="y",alpha=.15)

    ax=axes[2]
    active=r["methods"]["risk_local"]["by_feeder"]
    base=r["methods"]["best_fixed_local"]["by_feeder"]
    feeders=sorted(active)
    gains=[active[f]["served_kw"]-base[f]["served_kw"] for f in feeders]
    y=np.arange(len(feeders))
    ax.barh(y,gains,color=["#23857a" if g>0 else "#93a6b8" for g in gains])
    ax.set_yticks(y,[f.replace("active_","") for f in feeders]); ax.invert_yaxis()
    ax.axvline(0,color="black",lw=.5); ax.set_xlabel("风险选相 − 校准固定相 / kW")
    comp=r["comparisons"]["risk_local_vs_best_fixed_local"]
    ci=comp["served_gain_ci95"]
    ax.set_title(f"C. 逐馈线容量差：工况均值 {comp['served_gain']:+.2f} kW，95% CI [{ci[0]:.2f}, {ci[1]:.2f}]",loc="left",fontweight="bold")
    ax.grid(axis="x",alpha=.15)
    fig.suptitle("风险感知一比特补测 · 全新合成馈线",fontsize=17,fontweight="bold",y=.995)
    fig.text(.01,.005,f"12条全新合成馈线，{r['groups']}个工况组。安全容量是模型候选经最终潮流标签复核后的连续可服务功率，不是现场许可。",fontsize=9,color="#555")
    save(fig,"risk_comparison.png")


if __name__=="__main__":
    main()
