"""Exploratory control-specific sensitivity, preserving the same design guarantee."""
import numpy as np
from dataclasses import replace
from .config import EPS,RHO,E,networks,load,save,table,Tube,model
from .replay import NAMES,tally


def guards(net,p):
    n=p["through"]
    f=Tube(model(replace(net,powers=net.powers[:n])))
    s=f.demand()
    d=RHO*abs(s)
    cap=[]
    for a in (0,1):
        j=f.index(p["node"],a)
        cap.append(f.path(s,j,f.nominal_upper(s,j),d))
    pt=f.point(s)
    y=abs(pt.v).reshape(n,-1,3)[:,p["site"]]/E
    spread=f.enclose(pt,pt,d)[2].reshape(n,-1,3)[:,p["site"]]/E+EPS
    assert np.array_equal(y,np.asarray(p["ref"]))
    return y,spread,np.array(cap)<=p["power"]


def main():
    plans=load("plans")
    rows=load("replay")
    alt=[]
    for net in networks():
        for p in [p for p in plans if p["name"]==net.label]:
            x,r,blocked=guards(net,p)
            for q in rows:
                if (q["net"],q["style"])!=(net.label,p["style"]):
                    continue
                y=np.array(q["y"])
                match=(abs(y[:,None]-x)<=r).all(2)
                bad=(match[:,None,:]&blocked[None,:,:]).any(2)
                if bad.all(1).any():
                    raise ArithmeticError("Incompatible design")
                a=np.where(bad[:,0],1,np.where(bad[:,1],0,(y[:,1]>y[:,0]).astype(int)))
                fail=~np.array(q["feasible"],bool)[np.arange(len(a)),a]
                k=int(fail.argmax()) if fail.any() else None
                alt.append(dict(q,actions=a.tolist(),event=None if k is None else k+1,
                                kind="none" if k is None else "wrong" if any(q["feasible"][k]) else "physical"))
    save("alternate",alt)
    scores=[tally(alt,name,h) for name in NAMES for h in (1,3)]
    table("alternate_alerts",scores)
    print(next(x for x in scores if x["horizon"]==3 and x["method"]=="deviation"))


if __name__=="__main__":
    main()
