"""Sensitivity: hold request fixed, scale measured complex background uniformly."""
import json
import numpy as np
from .capacity import model,networks,sites
from .study import csv_file
from .feeders import OUT
from .frontier import mask,hit


def now(res,meas,err):
    if not (res>0).any(1).all():
        return "physical",[],0
    only_a=np.flatnonzero(res[:,1]<=0)
    only_b=np.flatnonzero(res[:,0]<=0)
    if not len(only_a) or not len(only_b):
        return 0,[],0
    gap=abs(meas[only_a,None]-meas[None,only_b]).max(3).reshape(-1,meas.shape[1])
    req=set(mask(x) for x in (gap>2*err))
    plan=hit(sorted(req))
    if plan is None:
        return "blind",[],len(gap)
    if not (gap[:,plan]>2*err).any(1).all():
        raise ArithmeticError("Placement fails")
    return len(plan),plan,len(gap)


def sample(net,c,power,alpha):
    s=net.powers*alpha
    v,i=c.solve(s)
    before=float(min((v.min()-.9)*10,(1.1-v.max())*10,1-i[:,0].max()/net.rated))
    if before<=0:
        return dict(alpha=alpha,pre=before,margin=None,v="pre",i="pre",sites=[],pairs=None)
    ids=sites(c,net,"remote")
    r=[]
    for a in [0,1]:
        z=s.copy()
        z[:,ids,a]+=power/len(ids)
        r.append(c.reserve(z).min(1))
    r=np.stack(r,axis=1)
    cost,obs,pairs=now(r,v,.002)
    return dict(alpha=alpha,pre=before,margin=float(r.max(1).min()),v=cost,i=now(r,i,1.)[0],
                sites=obs,pairs=pairs)


def experiment(net,request):
    c=model(net)
    records={}
    def step(a):
        if a not in records:
            records[a]=sample(net,c,request,a)
        return records[a]["v"] not in ("physical","pre")
    lo=1.
    if not step(lo):
        raise ArithmeticError("Unsafe initial condition")
    for j in range(1,41):
        hi=1.10**j
        if not step(hi):
            break
        lo=hi
    else:
        raise ArithmeticError("No bracket")
    for _ in range(10):
        mid=.5*(lo+hi)
        if step(mid):
            lo=mid
        else:
            hi=mid
    for f in (.25,.5,.75,.85,.9,.95,.98,.99,.995,.999):
        step(1+f*(lo-1))
    return [dict(name=net.label,watts=request,**records[a]) for a in sorted(records)]


def main():
    data=json.loads((OUT/"results.json").read_bytes())
    first={q["name"]:q["end"]-1 for q in data if q["style"]=="remote"}
    out=[]
    for net in networks():
        rows=experiment(net,int(first[net.label]*.90))
        out+=rows
        print(net.label,len(rows),[x["v"] for j,x in enumerate(rows) if not j or x["v"]!=rows[j-1]["v"]],flush=True)
    csv_file("growth.csv",out)
    (OUT/"growth.json").write_text(json.dumps(out,allow_nan=False,indent=1))


if __name__=="__main__":
    main()
