"""Refine commissioning-only drift intervals without visiting held-out states."""
from dataclasses import replace
import numpy as np
from .config import split,networks,load,save,table,EPS,RHO,KAPPA
from .envelope import Family,varied
from .lifetime import events,upper_samples,KINDS
from .tighten import directional


def improve(net,p,baseline):
    net=replace(net,powers=net.powers[:p["through"]])
    sl=slice(0,p["through"])
    def trial(t):
        u=t/24
        rho=RHO+.04*u
        dr=KAPPA*u
        eps=EPS*(1+u)
        f=Family(varied(net,dr*.5),p,sl)
        y,r,ok=directional(f,rho,dr,eps)
        safe=events(y,r,~ok,p,np.ones(f.n,int),2)>1
        v,d,b,tt,_=upper_samples(net,p,sl,rho,dr,True)
        fail=events(v,eps-d,b,p,np.ones(len(tt),int),2,True)==1
        if np.any(safe&fail):
            raise AssertionError("Inconsistent drift certificates")
        return safe,fail
    lo=np.array([baseline[k+"_lo"] for k in KINDS])
    hi=np.array([baseline[k+"_hi"] for k in KINDS])
    # Use only proved safety to advance a lower endpoint, concrete conflicts
    # to reduce an upper endpoint. No interpolation through indeterminate trials.
    tried=set()
    if (lo<25).any():
        for _ in range(8):
            choices=[v for v in range(1,25) if v not in tried and ((lo<=v)&(v<hi)).any()]
            if not choices:
                break
            t=24 if 24 in choices else max(choices,key=lambda v:np.maximum(0,np.minimum(v-lo+1,hi-v)).sum())
            safe,fail=trial(t)
            lo=np.where(safe,np.maximum(lo,t+1),lo)
            hi=np.where(fail,np.minimum(hi,t),hi)
            tried.add(t)
            if (lo>hi).any():
                raise AssertionError("Empty time interval")
    return dict(baseline,checks=sorted(tried),
                **{k+"_lo":int(lo[i]) for i,k in enumerate(KINDS)},
                **{k+"_hi":int(hi[i]) for i,k in enumerate(KINDS)})


def main():
    plans=load("plans")
    clocks=load("clock")
    rows=[]
    for net in networks():
        for p in [p for p in plans if p["name"]==net.label]:
            base=next(r for r in clocks if (r["net"],r["style"],r["mode"])==(net.label,p["style"],"joint"))
            rows.append(improve(net,p,base))
        print(net.label,len(rows),flush=True)
    save("joint",rows)
    table("joint",rows)


if __name__=="__main__":
    main()
