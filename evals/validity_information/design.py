"""Commission once per placement using design hours only."""
from dataclasses import replace
import numpy as np
from .config import networks,sites,Tube,model,split,threshold,save,EPS,RHO,E,STYLES


def commission(net,style):
    count=split(net.label)[0]
    net=replace(net,powers=net.powers[:count])
    c=model(net)
    f=Tube(c)
    s=f.demand()
    d=abs(s)*RHO
    node=int(sites(c,net,style)[0])
    cap=[]
    for a in range(2):
        j=f.index(node,a)
        hi=f.nominal_upper(s,j)
        cap.append(f.path(s,j,hi,d))
    cap=np.column_stack(cap)
    pt=f.point(s)
    delta=f.enclose(pt,pt,d)[2].reshape(count,-1,3)/E+EPS
    y=abs(pt.v).reshape(count,-1,3)/E
    pair=np.maximum(cap[:,None,0],cap[None,:,1])
    cost=np.full(len(net.parent),cap.max(1).min())
    left,right=np.where(pair<cost[0])
    for u,v in zip(left,right):
        hit=(abs(y[u]-y[v])<=delta[u]+delta[v]).all(1)
        cost[hit]=np.minimum(cost[hit],pair[u,v])
    spread=np.ptp(y,axis=0).max(1)
    site=int(max(range(len(cost)),key=lambda k:(cost[k],spread[k])))
    target=float(cost[site]*.99)
    default=int(cap.min(0).argmax())
    flip=cap[:,default]<=target
    obs=y[:,site]
    r=delta[:,site]
    triggers=np.column_stack((obs[flip],r[flip]))
    for h in range(count):
        if cap[h,1-default]<=target:
            if (abs(obs[flip]-obs[h])<=r[flip]+r[h]).all(1).any():
                raise AssertionError("Incompatible commissioning boxes")
    return dict(name=net.label,style=style,through=count,site=site,site_bus=net.buses[site],
                node=node,power=target,default=default,triggers=triggers.tolist(),
                ref=obs.tolist(),thresholds=threshold(obs),buses=len(net.buses),profiles=net.count,
                base_limit=float(cap.min(0).max()),meter_limit=float(cost[site]),rating=f.rating)


if __name__=="__main__":
    plans=[]
    for net in networks():
        for st in STYLES:
            plan=commission(net,st)
            plans.append(plan)
            print(net.label,st,round(plan["power"]),len(plan["triggers"]),flush=True)
    save("plans",plans)
