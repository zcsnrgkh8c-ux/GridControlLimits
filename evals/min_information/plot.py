"""Chart of guaranteed vs full-information service, no interpolation across a jump."""
from .exact import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"axes.unicode_minus":False})
def draw():
    fig,axes=plt.subplots(1,2,figsize=(11,4.85))
    fig.subplots_adjust(left=.073,right=.970,top=.685,bottom=.20,wspace=.14)
    fig.text(.032,.893,"线路电阻与单相负荷的保证接入容量",weight="bold",fontsize=17,color="#142f4a")
    fig.text(.033,.806,"相电压 230 V     每相上限 80 A     X/R = 0.4     电压误差 ±0.002 pu     三个隐藏状态",fontsize=10,color="#46657c")
    for j,(ax,g) in enumerate(zip(axes,SOURCES)):
        r0=critical(g,EPS)
        lo=np.linspace(.005,r0,100)
        hi=np.linspace(r0,.13,150)
        thermal=np.vectorize(ceiling)
        f=lambda r:(thermal(r)-LOW)/1000
        b=lambda r:(thermal(r)-max(SOURCES[g]))/1000
        ax.axvspan(.005,r0,color="#fcf1e4")
        ax.plot(lo,f(lo),color="#264f77",lw=2.3,ls="--")
        ax.plot(hi,b(hi),color="#95a4b9",lw=2.2,ls=":")
        ax.plot(lo,b(lo),color="#007968",lw=3)
        ax.plot(hi,f(hi),color="#007968",lw=3)
        ax.plot([r0,r0],[b(r0),f(r0)],ls="--",color="#bb641e",lw=1.4)
        ax.scatter([r0,r0],[b(r0),f(r0)],s=38,edgecolor="#007968",facecolor=["#007968","#ffffff"],zorder=5)
        ax.text(r0+.003,(b(r0)+f(r0))/2,f"临界 {r0:.5f} Ω",fontsize=9,color="#a34b10",bbox=dict(facecolor="white",alpha=.85,edgecolor="none"))
        for r,top in [(.01,False),(.05,True)]:
            val=f(r) if top else b(r)
            ax.scatter(r,val,s=38,color="#007968",zorder=7)
            ax.annotate(f"{val:.2f}",(r,val),xytext=(2,8),textcoords="offset points",color="#005d52",size=10,weight="bold")
        ax.set_title(["Ⅰ    一个重载相  ·  可用 1 bit","Ⅱ    两个重载相  ·  可用 2 bit"][j],loc="left",fontsize=11,color="#213a54",pad=9)
        ax.set(xlim=(.005,.13),ylim=(5.5,17.9),xlabel="每相串联电阻 R  (Ω)")
        ax.set_xticks([.01,.03,.05,.07,.09,.11,.13])
        ax.set_yticks([6,8,10,12,14,16])
        ax.grid(axis="y",color="#dfebef")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5,labelsize=9,colors="#516273")
    axes[0].set_ylabel("新增功率  (kW)")
    fig.text(.034,.037,"绿色实线为带噪电压的保证容量。左侧阴影内三种状态可给出相同读数，蓝色虚线为满信息容量，灰色点线为零消息容量。",size=9,color="#415774")
    fig.savefig(OUT/"capacity.png",dpi=133)
if __name__=="__main__":
    draw()
