"""One-page comparison rendered from the saved, unmodified score tables."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from .data import OUT, read


def main():
    for font in ("C:/Windows/Fonts/msyh.ttc","/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(font).exists():
            font_manager.fontManager.addfont(font)
            plt.rcParams["font.family"]=font_manager.FontProperties(fname=font).get_name()
            break
    src = read(OUT/"results.json")
    navy,gray,teal,blue,red = "#162B42","#53667C","#00796A","#385ECD","#B54731"
    fig = plt.figure(figsize=(11.4,7.1),facecolor="#FAFBFD")
    ax=fig.add_axes([0,0,1,1])
    ax.set_xlim(0,100)
    ax.set_ylim(0,100)
    ax.axis("off")
    def tx(x,y,s,size=11,c=navy,bold=False,right=False):
        ax.text(x,y,s,va="center",ha="right" if right else "left",color=c,
                fontsize=size,fontweight="bold" if bold else "normal")
    tx(4,94,"首选动作通过率随馈线而变",21,bold=True)
    tx(96,94,"VoltPilot   /   2026.12.17",10,gray,right=True)
    tx(4,87,"每次留出整条馈线。只有每种可能读数下选出的相都通过 OpenDSS 复核，该请求才计为成功。",11,gray)
    tx(4,79,"馈线",10,gray)
    tx(23,79,"困难请求数",10,gray,right=True)
    tx(72,79,"电压规则",10,blue,True,True)
    tx(83,79,"JEPA 风格",10,teal,True,True)
    tx(96,79,"差值 / 百分点",10,gray,False,True)
    xs=lambda n:27+n*.355
    for v in (0,25,50,75,100):
        ax.plot([xs(v)]*2,[18,75],lw=.8,color="#DCE4EE",zorder=1)
        ax.text(xs(v),79,f"{v}%",color=gray,fontsize=9,ha="center",va="center")
    def line(label,group,name,y,highlight=False):
        r=src[group][name]
        v,j=[r["methods"][k]["hard_pct"] for k in ("voltage","jepa")]
        if highlight:
            ax.add_patch(Rectangle((3,y-3.2),94,6.4,color="#E8F3F3" if j>v else "#FAECE7",zorder=0))
        tx(4,y,label,10.5,navy,highlight)
        tx(23,y,f'{r["hard"]:,}',10.5,navy,highlight,True)
        ax.plot([xs(v),xs(j)],[y+.45,y-.45],lw=2,color="#97A9BC",zorder=2)
        ax.scatter(xs(v),y+.45,s=48,facecolor="white",edgecolor=blue,linewidths=1.7,zorder=4)
        ax.scatter(xs(j),y-.45,s=48,color=teal,edgecolor="white",linewidths=.6,zorder=5)
        tx(72,y,f"{v:.1f}%",11,blue,highlight,True)
        tx(83,y,f"{j:.1f}%",11,teal,highlight,True)
        tx(96,y,f"{j-v:+.1f}",11,teal if j>=v else red,True,True)
    for label,name,y in (("中国 10 kV","cn_10kv_demo",71),("IEEE 13","ieee13",64.5),
                         ("IEEE 34","ieee34",58),("IEEE 123","ieee123",51.5)):
        line(label,"original",name,y)
    line("内置馈线轮流留出","original","overall",44.5,True)
    line("Fork10","unseen","fork10",34.5)
    line("Tree416","unseen","tree416",28)
    line("新增合成馈线","unseen","overall",21,True)
    tx(4,11,"困难请求均有可行方案，且存在至少一个失败动作。各合计按请求数加权，功率档之间存在相关性。",10,gray)
    tx(4,5.7,"模型取五个固定种子的平均分。新增两条合成馈线均未参与训练或校准，结果只适用于本次仿真。",10,gray)
    fig.savefig(OUT/"comparison.png",dpi=155,facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__=="__main__":
    main()
