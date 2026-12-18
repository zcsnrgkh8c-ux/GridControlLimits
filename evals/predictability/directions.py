"""Same past, same increment, different location or phase, fixed request."""
import csv
import numpy as np
from .data import get, table, OUT, networks, model, Tube, E, decide, EPS
from evals.validity_information.replay import paths


def evaluate(f,p,s):
    pt = f.point(s)
    zero = np.zeros_like(s.real)
    pre,_,dv,_ = f.enclose(pt,pt,zero)
    j = p["site"]
    y = abs(pt.v.reshape(len(s),-1,3)[:,j])/E
    assert dv.reshape(len(s),-1,3)[:,j].max()/E < EPS
    a = np.array([decide(r,p) for r in y])
    q = s.copy()
    q[np.arange(len(q)),[f.index(p["node"],z) for z in a]] += p["power"]
    end = f.point(q)
    good,bad,_,_ = f.enclose(end,end,zero)
    return pre,a,good,bad,f.slack(end)


def main():
    with (OUT/"continuous.csv").open(encoding="utf-8-sig") as fp:
        rows = [r for r in csv.DictReader(fp) if r["local"]=="1" and r["h"]=="1" and r["constructive"]=="1"]
    examples = []
    for n in networks():
        f = Tube(model(n))
        s = f.demand()
        for p in [a for a in get("plans") if a["name"]==n.label]:
            cap = abs(np.diff(s[:p["through"]].real,axis=0)).max(0)
            seen = set()
            for r in rows:
                if r["net"]!=n.label or r["style"]!=p["style"]:
                    continue
                j = f.index(n.buses.index(r["bus"]),int(r["phase"]))
                t = int(r["hour"])-1
                inc = float(r["inc_W"])
                ids = np.r_[j,np.flatnonzero((cap>=inc)&(np.arange(len(cap))!=j))]
                if len(ids)<2:
                    continue
                test = np.repeat(s[t:t+1],len(ids),axis=0)
                test[np.arange(len(ids)),ids] += inc
                pre,a,good,bad,slack = evaluate(f,p,test)
                assert pre[0] and bad[0]
                for k in np.flatnonzero(pre & good & (a==a[0])):
                    same = bool(ids[k]%3==j%3)
                    if same in seen:
                        continue
                    pair = test[k:k+1]
                    if not paths(f,pair,f.point(pair),p,f.point)[0,a[k]]:
                        continue
                    seen.add(same)
                    examples.append(dict(net=n.label,style=p["style"],hour=t+1,inc_W=inc,
                        same_phase=same,request_phase="ABC"[a[k]],request_W=p["power"],
                        failed_bus=r["bus"],failed_phase="ABC"[j%3],safe_bus=n.buses[f.c.active[ids[k]//3]],
                        safe_phase="ABC"[ids[k]%3],failed_slack=slack[0].min(),safe_slack=slack[k].min()))
                if len(seen)==2:
                    break
    table("directions",examples)
    print(len(examples),sum(r["same_phase"] for r in examples))


if __name__=="__main__":
    main()
