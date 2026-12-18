"""Offline budget explorer and two-panel plot from the computed Pareto set."""
from pathlib import Path
import pandas as pd
from .build import OUT


def main():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    d=pd.read_csv(OUT/"frontier.csv")
    c=pd.read_csv(OUT/"comparison.csv")
    fig,axes=plt.subplots(1,2,figsize=(10.4,3.6),sharey=True,layout="constrained")
    for ax,kind,name in zip(axes,("mixed","drift"),("09   /   Mixed futures","07   /   Drift windows")):
        t=d[d.kind==kind]
        x,y=t.bits_per_request.to_numpy(),100*t.capacity.to_numpy()
        base=100*c[(c.kind==kind)&(c["mode"]=="curtail")].capacity.item()
        ax.step([*x,1.15],[*y,y[-1]],where="post",lw=2.4,color="#087668")
        ax.axhline(base,color="#b36434",linestyle="--")
        ax.text(.90,base+.3,"Fixed phase",ha="center",color="#994620",fontsize=9)
        for b in (0,.5,x[-1]):
            r=t[t.bits_per_request<=b].iloc[-1]
            ax.plot(r.bits_per_request,r.capacity*100,"o",color="#173953")
            ax.annotate(f"{r.capacity*100:.2f}%",(r.bits_per_request,r.capacity*100),
                        xytext=(3 if b==0 else -15,8),textcoords="offset points",color="#173953")
        ax.set(xlim=(-.025,1.15),ylim=(85,96.8),xlabel="Added uplink bits / request")
        ax.set_title(name,loc="left",color="#173953")
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Certified share of requested power (%)")
    fig.savefig(OUT/"frontier.png",dpi=200)
    plt.close(fig)
    template=Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    bases=c[c["mode"]=="curtail"].set_index("kind").capacity.to_json(double_precision=15)
    (OUT/"experiment.html").write_text(template.replace("__DATA__",d.to_json(orient="records")).replace("__BASE__",bases),encoding="utf8")


if __name__=="__main__":
    main()
