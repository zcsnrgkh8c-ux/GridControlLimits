"""Visualize counts with a common denominator and the two conditional rates."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Rectangle
from .dataset import OUT, read


def main():
    for fp in ("C:/Windows/Fonts/msyh.ttc","/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"]=font_manager.FontProperties(fname=fp).get_name()
            break
    result=read(OUT/"test_results.json")
    data=result["methods"]
    navy,slate,red,gold,green="#14283D","#4C6276","#C2463B","#EBA436","#007565"
    bg="#FAFBFD"
    fig=plt.figure(figsize=(11.6,6.55),facecolor=bg)
    ax=fig.add_axes((0,0,1,1))
    ax.set_xlim(0,100)
    ax.set_ylim(0,100)
    ax.axis("off")
    def text(x,y,txt,size=10,color=navy,heavy=False,ha="left"):
        ax.text(x,y,txt,fontsize=size,color=color,weight="bold" if heavy else "normal",
                va="center",ha=ha)
    text(3.8,94,"分约束监督分类的总误判最少",19,navy,True)
    text(96.1,94,"VoltPilot   /   2026.12.17",10,slate,False,"right")
    text(3.8,86,"8 条未参与训练或校准的合成馈线，39,960 个候选动作。各方法在校准集保留 95% 的真可行动作。",11,slate)
    text(3.8,77,"方法",10,slate)
    for x,title,clr in ((24,"误纳数",red),(35,"漏选数",gold)):
        ax.add_patch(Rectangle((x,76),1.2,2.0,color=clr))
        text(x+1.8,77,title,10,slate)
    for x,title in ((63,"总误判率"),(74,"误纳比例"),(85,"漏选率"),(96,"集合全对")):
        text(x,77,title,10,slate,False,"right")
    rows=(("single","单一监督分类"),("single_jepa","单一 JEPA"),
          ("heads_jepa","分约束 JEPA"),("heads","分约束监督分类"),
          ("direct","直接回归裕度"),("residual","回归裕度变化量"))
    for row,(name,label) in enumerate(rows):
        y=69-row*8.45
        bold=name=="heads"
        if bold:
            ax.add_patch(Rectangle((2.7,y-3.85),94.6,7.7,facecolor="#DFEFEA",edgecolor="none"))
        text(3.8,y,label,11,green if bold else navy,bold)
        a=data[name]["primary"]
        left=24
        for k,tint in (("fp",red),("fn",gold)):
            width=28*a[k]/4700
            ax.add_patch(Rectangle((left,y-1.7),width,3.4,color=tint,linewidth=0))
            left+=width
        text(left+0.65,y,f'{a["fp"]+a["fn"]:,}',9.3,navy,bold)
        for x,m in ((63,"error"),(74,"wrong_share"),(85,"miss"),(96,"exact")):
            text(x,y,f'{a[m]:.2f}%',10.8,green if bold else navy,bold,"right")
    ax.plot([3.8,96],[20,20],color="#D7E0E9",lw=1)
    text(3.8,14.3,"误纳比例按预测可行的动作计算，漏选率按真实可行的动作计算。每次三个相的可行性全部判对才计入集合全对。",9.5,slate)
    text(3.8,8.4,"分约束监督分类漏掉 1,219 / 24,382 个可行动作，实际漏选率 4.9996%。多漏 1 个就会超过 5%。",9.5,slate)
    fig.savefig(OUT/"constraint_tradeoff.png",dpi=155,facecolor=bg)
    plt.close(fig)


if __name__=="__main__":
    main()
