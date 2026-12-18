"""Two-sided first-failure certificates. All times below are 1-based."""
from itertools import product
import numpy as np
from .config import EPS,RHO,KAPPA,save,load,networks,split,table
from .envelope import Family,chord,witness

PROCESSES=("joint","load","R","meter")
KINDS=("rule","sensor","physical")


def frozen(y,r,p,inner):
    # For the lower proof only, a single containing trigger suffices. For upper
    # witnesses use the center/corners outside the entire union.
    default=p["default"]
    tr=np.asarray(p["triggers"]).reshape(-1,6)
    off=abs(y[:,None]-tr[:,:3])
    other=(off<=r[:,None]+tr[:,3:]).all(2).any(1)
    if inner:
        base=np.zeros(len(y),bool)
        for z in [(0,0,0),*product((-1,1),repeat=3)]:
            base|=~(abs((y+r*z)[:,None]-tr[:,:3])<=tr[:,3:]).all(2).any(1)
    else:
        base=~(off+r[:,None]<=tr[:,3:]).all(2).any(1)
    return np.column_stack((base,other))[:,::1 if default==0 else -1]


def first_event(x,time,beyond):
    return int(time[x].min(initial=beyond))


def events(y,rad,failed,p,time,beyond,inner=False):
    idx=p["site"]
    y=y[:,idx]
    rad=rad[:,idx]
    if (rad<0).any():
        raise ValueError("Empty witness interval")
    fail_rule=first_event((frozen(y,rad,p,inner)&failed).any(1),time,beyond)
    physical=first_event(failed.all(1),time,beyond)
    a=np.flatnonzero(failed[:,0]&(time<physical))
    b=np.flatnonzero(failed[:,1]&(time<physical))
    sensor=physical
    if len(a) and len(b):
        conflict=(abs(y[a,None]-y[b])<=rad[a,None]+rad[b]).all(2)
        sensor=min(sensor,int(np.maximum(time[a,None],time[b])[conflict].min(initial=beyond)))
    # If a concrete conflicting pair is exhibited, every rule, including this
    # one, has a failure. Conversely use implications to tighten all brackets.
    if inner:
        fail_rule=min(fail_rule,sensor)
    else:
        sensor=max(sensor,fail_rule)
    return np.array([fail_rule,sensor,physical],int)


def repair(y,r,safe,p):
    """One extra bus must hit all remaining incompatible pairs."""
    if not safe.any(1).all():
        return None
    a=np.flatnonzero(~safe[:,0])
    b=np.flatnonzero(~safe[:,1])
    if not len(a) or not len(b):
        return [p["site"]]
    sep=(abs(y[a,None]-y[b])>r[a,None]+r[b]).any(3)
    rest=sep[~sep[:,:,p["site"]]]
    if not len(rest):
        return [p["site"]]
    if not rest.any(1).all():
        return None
    chosen=[p["site"]]
    while len(rest):
        j=int(rest.sum(0).argmax())
        chosen.append(j)
        rest=rest[~rest[:,j]]
    return chosen


def classify(lo,hi,where,horizon):
    if lo[0]>horizon:
        return "safe"
    if hi[2]<=horizon:
        return "physical"
    if hi[0]<=horizon and lo[1]>horizon:
        return "update"
    if hi[1]<=horizon and where is not None:
        return "add"
    return "unresolved"


def upper_samples(net,p,sl,rho,k,rich):
    parts=[witness(net,p,sl,rho,dr,rich) for dr in ([0.,k] if k else [0.])]
    return tuple(np.concatenate(block) for block in zip(*parts))


def audit(net,p,sl):
    f=Family(net,p,sl)
    y,r,ok=f.evaluate(f.radii(RHO,KAPPA),EPS)
    h=f.n
    lo=events(y,r,~ok,p,np.arange(1,h+1),h+1)
    obs,err,bad,tt,initial=upper_samples(net,p,sl,RHO,KAPPA,True)
    hi=events(obs,EPS-err,bad,p,tt+1,h+1,True)
    where=repair(y,r,ok,p)
    if not np.all(lo<=hi) or (where is not None and hi[2]<=h):
        raise ArithmeticError((net.label,p["style"],sl,lo,hi))
    label=classify(lo,hi,where,h)
    if label=="add" and len(where)<2:
        raise ArithmeticError("No additional sensor required")
    return dict(net=net.label,style=p["style"],first=sl.start+1,last=sl.stop,hours=h,
                site=p["site_bus"],watts=p["power"],status=label,
                config=[] if where is None else [net.buses[k] for k in where],
                q=f.qmax,qbranch=f.qbranch,initial=bool(initial.any()),
                **{k+"_lo":int(lo[j]) for j,k in enumerate(KINDS)},
                **{k+"_hi":int(hi[j]) for j,k in enumerate(KINDS)})


def clock(net,p):
    """Conditional stress clock. No later loads are accessed."""
    sl=slice(0,p["through"])
    f=Family(net,p,sl)
    base=f.radii(RHO,0.)
    horizons={"load":f.radii(RHO+.04,0.),"R":f.radii(RHO,KAPPA),
              "joint":f.radii(RHO+.04,KAPPA),"meter":base}
    output=[]
    cache={}
    for mode in PROCESSES:
        lo=np.full(3,25)
        hi=np.full(3,25)
        for t in range(1,25):
            u=t/24
            eps=EPS*(1+u) if mode in ("joint","meter") else EPS
            y,r,ok=f.evaluate(chord(base,horizons[mode],u),eps)
            lo=np.minimum(lo,events(y,r,~ok,p,np.full(f.n,t),25))
            # Sample admissible corners every six ticks. A missing upper witness
            # is right censoring, never a proof that the task survives the horizon.
            if t%6==0:
                rho=RHO+(.04*u if mode in ("joint","load") else 0)
                k=KAPPA*u if mode in ("joint","R") else 0.
                if (rho,k) not in cache:
                    cache[rho,k]=upper_samples(net,p,sl,rho,k,False)
                obs,err,bad,tt,_=cache[rho,k]
                hi=np.minimum(hi,events(obs,eps-err,bad,p,np.full(len(tt),t),25,True))
        if (lo>hi).any():
            raise ArithmeticError((net.label,mode,lo,hi))
        output.append(dict(net=net.label,style=p["style"],mode=mode,q=f.qmax,qbranch=f.qbranch,
                           **{k+"_lo":int(lo[j]) for j,k in enumerate(KINDS)},
                           **{k+"_hi":int(hi[j]) for j,k in enumerate(KINDS)}))
    return output


def main():
    from collections import Counter
    plans=load("plans")
    clocks=[]
    audits=[]
    for net in networks():
        for p in [q for q in plans if q["name"]==net.label]:
            clocks.extend(clock(net,p))
            for a,b in split(net.label)[1]:
                audits.append(audit(net,p,slice(a,b)))
        print(net.label,len(audits),Counter(x["status"] for x in audits),flush=True)
    for name,data in [("clock",clocks),("audit",audits)]:
        save(name,data)
        table(name,data)


if __name__=="__main__":
    main()
