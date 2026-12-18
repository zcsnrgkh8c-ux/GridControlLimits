"""Causal decision and warning replay. The detector never receives power flow labels."""
from math import comb
from dataclasses import replace
import numpy as np
from .config import networks,split,load,save,table,signals,decide,model,Tube,EPS,KAPPA,E,SEED
from .envelope import varied

NAMES=("novelty","deviation","change","persistent")


class Alarm:
    def __init__(self,plan):
        self.reference=np.array(plan["ref"])
        self.q=np.array(plan["thresholds"])
        self.last=None
        self.previous=False

    def observe(self,y):
        # No current decision success flag, later timestamp or hidden state.
        distance,dev=signals(np.asarray(y),self.reference)
        jumped=False if self.last is None else bool(abs(y-self.last).max()>self.q[2])
        novel=bool(distance>self.q[0])
        alerts=(novel,bool(dev>self.q[1]),jumped,novel and self.previous)
        self.last=y.copy()
        self.previous=novel
        return alerts


def paths(f,s,pt,p,solve):
    """Subdivide only when curvature of the AC ramp prevents a direct proof."""
    result=np.zeros((len(s),2),bool)
    for a in (0,1):
        j=f.index(p["node"],a)
        def at(x):
            power=s.copy()
            power[:,j]+=x*p["power"]
            return solve(power)
        def interval(left,right,x0,x1,ids,depth):
            if not len(ids):
                return
            v0,v1=left.sample(ids),right.sample(ids)
            zero=np.zeros_like(v1.i.real)
            ok=f.enclose(v0,v1,zero)[0]
            bad=f.enclose(v1,v1,zero)[1]
            if (ok&bad).any():
                raise AssertionError("Inconsistent ramp labels")
            proved[ids[bad]]=False
            rest=ids[~ok&~bad]
            if len(rest):
                if not depth:
                    raise ArithmeticError("Unresolved ramp")
                x=.5*(x0+x1)
                mid=at(x)
                interval(left,mid,x0,x,rest,depth-1)
                interval(mid,right,x,x1,rest[proved[rest]],depth-1)
        prev=pt
        proved=np.ones(len(s),bool)
        for k in range(1,9):
            end=at(k/8)
            interval(prev,end,(k-1)/8,k/8,np.flatnonzero(proved),10)
            prev=end
        result[:,a]=proved
    return result


def truth(net,p,slopes):
    start,windows=split(net.label)
    groups=np.array([list(range(a,b)) for a,b in windows])
    v=np.empty((len(net.powers),3))
    good=np.zeros((len(net.powers),2),bool)
    for delta in np.unique(slopes):
        hours=groups[:,slopes==delta].ravel()
        sub=replace(varied(net,delta),powers=net.powers[hours])
        f=Tube(model(sub))
        s=f.demand()
        pt=f.point(s)
        v[hours]=abs(pt.v.reshape(len(hours),-1,3)[:,p["site"]])/E
        if not f.enclose(pt,pt,abs(s)*0)[0].all():
            raise ArithmeticError("Base operation not safe")
        good[hours]=paths(f,s,pt,p,f.point)
    return v,good


def run_window(p,a,b,x,ok,noise):
    alarm=Alarm(p)
    reports=[]
    decisions=[]
    for t in range(a,b):
        y=x[t]+noise[t-a]
        reports.append(alarm.observe(y))
        decisions.append(decide(y,p))
    # Labeling occurs after the full stream of alerts has been generated.
    failed=~ok[np.arange(a,b),decisions]
    first=int(failed.argmax()) if failed.any() else b-a
    status="none" if first==b-a else ("wrong" if ok[a+first].any() else "physical")
    return dict(net=p["name"],style=p["style"],first=a+1,last=b,n=b-a,event=first+1 if failed.any() else None,
                kind=status,alerts=np.asarray(reports,int).T.tolist(),actions=decisions)


def tally(stream,name,h):
    counts=dict(windows=0,events=0,cold=0,eligible=0,hit=0,clean=0,clean_alarm=0,
                pos=0,neg=0,tp=0,fp=0)
    leads=[]
    ref=0.
    for row in stream:
        flag=np.asarray(row["alerts"][NAMES.index(name)],bool)
        has=row["event"] is not None
        # An observed event censors decisions at and following its onset. If no
        # event is observed, require the full future horizon for every negative.
        end=row["event"]-1 if has else max(0,len(flag)-h)
        if has and end==0:
            counts["cold"]+=1
        y=(np.arange(end)>=end-h)&has
        z=flag[:end]
        hits=np.flatnonzero(y&z)
        counts["windows"]+=1
        counts["events"]+=int(has)
        counts["pos"]+=int(y.sum())
        counts["neg"]+=int((~y).sum())
        counts["tp"]+=len(hits)
        counts["fp"]+=int((~y&z).sum())
        if has and end>0:
            counts["eligible"]+=1
            k=int(z.sum())
            ref+=1-comb(end-int(y.sum()),k)/comb(end,k)
            if len(hits):
                counts["hit"]+=1
                leads.append(end-int(hits[0]))
        elif not has:
            counts["clean"]+=1
            counts["clean_alarm"]+=int(z.any())
    def ratio(a,b):
        return float(a/b) if b else None
    return dict(method=name,horizon=h,**counts,random_expected=ref,
                recall=ratio(counts["hit"],counts["eligible"]),
                precision=ratio(counts["tp"],counts["tp"]+counts["fp"]),
                fpr=ratio(counts["fp"],counts["neg"]),
                lead=float(np.mean(leads)) if leads else None)


def main():
    plans=load("plans")
    streams={k:[] for k in ("clean","R","noise",*[str(j) for j in range(20)])}
    details=[]
    for net in networks():
        start,wins=split(net.label)
        wlen=wins[0][1]-wins[0][0]
        # One chronological drift path across held-out hours, no daily reset.
        line=np.linspace(0,KAPPA,len(net.powers)-start)
        for p in [q for q in plans if q["name"]==net.label]:
            const=truth(net,p,np.zeros(wlen))
            # Each continuous R level is evaluated on just its own hour.
            dyn=dynamic_truth(net,p,line,start)
            for a,b in wins:
                noise0=np.zeros((b-a,3))
                for j in range(20):
                    # Same realization across siting tasks and impedance ablations.
                    idx=int(net.label.split("_T")[1])
                    noise=np.random.default_rng([SEED,j,idx,a]).uniform(-EPS,EPS,(b-a,3))
                    mainrow=run_window(p,a,b,*dyn,noise)
                    streams[str(j)].append(mainrow)
                    if not j:
                        for key,inputs,e in (("clean",const,noise0),("R",dyn,noise0),("noise",const,noise)):
                            streams[key].append(run_window(p,a,b,*inputs,e))
                        details.append(dict(**mainrow,y=(dyn[0][a:b]+noise).tolist(),
                            feasible=dyn[1][a:b].astype(int).tolist(),resistance=line[a-start:b-start].tolist()))
        print(net.label,len(details),flush=True)
    rows=[dict(replay=k,**tally(stream,name,h)) for k,stream in streams.items()
          for name in NAMES for h in (1,3)]
    table("alerts",rows)
    save("alerts",rows)
    save("replay",details)
    save("other_events",{k:[r["event"] for r in v] for k,v in streams.items()})
    print([r for r in rows if r["replay"]=="0" and r["horizon"]==3])


def dynamic_truth(net,p,line,start):
    v=np.zeros((len(net.powers),3))
    good=np.zeros((len(net.powers),2),bool)
    f=Tube(model(net))
    s=f.demand()[start:]
    z=f.c.zh
    resistance=z.real-f.c.src_z.real*np.tile(np.eye(3),(len(net.buses),len(f.c.active)))
    # Solve many different real line impedances in parallel. The interval
    # checks use one upper bound on |Z| for the entire time series.
    def solve(power):
        u=f.c.e
        for _ in range(100):
            i=np.conj(power/u)
            w=f.c.e-i@f.c.za.T-line[:,None]*(i@resistance[f.cols].T)
            if abs(w-u).max()<1.e-9:
                break
            u=w
        else:
            raise ArithmeticError("Unconverged varying-R path")
        volts=np.tile(f.c.e[:3],len(net.parent))-i@z.T-line[:,None]*(i@resistance.T)
        residual=abs(power-volts[:,f.cols]*np.conj(i))
        if not np.isfinite(residual).all() or residual.max()>1.e-4:
            raise ArithmeticError("Residual")
        from evals.robust_information.tube import Point
        return Point(i,volts,residual)
    # Absolute Z at maximum resistance majorizes each sample's fixed matrix.
    f.za=abs(z[f.cols]+KAPPA*resistance[f.cols])
    f.zh=abs(z+KAPPA*resistance)
    pt=solve(s)
    v[start:]=abs(pt.v.reshape(len(s),-1,3)[:,p["site"]])/E
    if not f.enclose(pt,pt,abs(s)*0)[0].all():
        raise ArithmeticError("Pre-state violation")
    good[start:]=paths(f,s,pt,p,solve)
    return v,good


if __name__=="__main__":
    main()
