"""Reproduce tables and certificates with python -m evals.radial_information.study."""
import csv
import json
from dataclasses import asdict
from itertools import combinations
import numpy as np
from .network import CASES, E, ERR, OUT, PAIRS, TREES, Feeder, Tree, demand
from .sensors import bounds, count, design


def exhaustive(y,rad,allowed,eps):
    """Independently check every nonempty subset of modes and every bus mask."""
    n=len(y)
    b=y.shape[1]//3
    groups=np.arange(1,1<<n)[:,None]>>np.arange(n)&1
    incompatible=(groups @ (~allowed).astype(int)>0).all(1)
    use=groups[incompatible].astype(bool)[:,:,None]
    if not use.size:
        return [0],0
    left=np.where(use,y-rad,-np.inf).max(1)
    right=np.where(use,y+rad,np.inf).min(1)
    gap=np.maximum(0,(left-right).reshape(len(use),b,3).max(2)/2)
    best=np.zeros(b+1)
    for k in range(1,b+1):
        sets=np.array(list(combinations(range(b),k)))
        best[k]=gap[:,sets].max(2).min(0).max()
    feasible=np.flatnonzero(best>eps)
    return best.tolist(),int(feasible[0]) if feasible.size else None


def independent_box(f,m,scale=1.):
    """Exact *one-bus* projections only, independent phases and nonnegative PQ."""
    if f.tree.mutual or not np.all(m["guaranteed"]|m["fails"]):
        raise ValueError("Need separable phases and constant labels per mode")
    s,d=demand()
    lo=abs(f.solve(s+d*scale)[0]).reshape(9,-1)/E
    hi=abs(f.solve(s-d*scale)[0]).reshape(9,-1)/E
    if (hi<lo).any() or (s-d*scale<0).any():
        raise ValueError("Invalid monotone range")
    info=design((hi+lo)/2,(hi-lo)/2,m["actual"],ERR,False)
    return info["critical_single"]


def check_labels(m):
    expected=np.array([[a not in pair for a in range(3)] for pair in PAIRS])
    if not (np.array_equal(expected,m["guaranteed"]) and np.array_equal(~expected,m["fails"])):
        raise ArithmeticError("Cannot assume fixed action sets")


def example(t):
    f=Feeder(t)
    m=f.model()
    check_labels(m)
    result=bounds(m,ERR)
    y=m["center"]
    for key,rad,actions in (("center",np.zeros_like(y),m["actual"]),
                            ("outer",m["radius"],m["guaranteed"])):
        curve,optimum=exhaustive(y,rad,actions,ERR)
        rec=result[key]
        if (count(rec["sites"])!=optimum or abs(curve[1]-max(rec["critical_single"]))>1e-12
                or abs(curve[-1]-rec["critical_all"])>1e-12):
            raise AssertionError(t.name)
        rec["budget_curve"]=curve
    obs=result["center"]
    if obs["sites"] is None:
        idx=obs["weakest"]
        z=(y[idx].max(0)+y[idx].min(0))/2
        if abs(y[idx]-z).max()>ERR or m["actual"][idx].all(0).any():
            raise AssertionError("Not a collision")
        obs["common_voltage_pu"]=z.tolist()
    else:
        if len(result["outer"]["on_sites"])!=result["intervals"]["tests"][0]:
            raise AssertionError("Joint minimum not attained")
    result["single_exact"]=None if t.mutual else independent_box(f,m)
    for k in (.25,4,19):
        control=bounds(f.model(k),ERR)
        result[str(k)]=dict(intervals=control["intervals"],center=control["center"]["status"],
                            outer=control["outer"]["status"])
    current=dict(m,center=m["current"],radius=m["current_radius"])
    result["current_1A"]=bounds(current,1.)
    result.update(tree=asdict(t),beta=m["beta"],allowed=m["actual"].tolist(),
                  voltage_pu=y.tolist(),radius_pu=m["radius"].tolist(),
                  shared_R_mohm=float(f.z[21,24].real*1000/(1+t.mutual)))
    return result


def scan(r,scale=1.):
    f=Feeder(TREES[0].with_trunk(float(r)))
    m=f.model(uncertainty=scale)
    check_labels(m)
    res=bounds(m,ERR,False)
    linear=design(m["linear"],np.zeros_like(m["center"]),m["actual"],ERR,False)
    # Independent phases and nonnegative real powers. Per-bus linear projection is exact.
    _,d=demand()
    width=scale*d.reshape(9,-1)@f.z.real.T/E**2
    lin_robust=max(design(m["linear"],width,m["actual"],ERR,False)["critical_single"])
    if scale==1. and abs(lin_robust-(14.17*(r+2)-9.6)/(2*E**2))>1e-12:
        raise AssertionError("Shared-path formula disagrees with projection")
    exact=independent_box(f,m,scale)
    lower,upper=res["intervals"]["sites"]
    robust=max(exact)
    if robust<=ERR:
        lower=max(2,lower)
    else:
        upper=1
    if lower!=upper:
        raise ValueError("Unresolved configuration")
    return dict(R_mohm=float(r),linear=max(linear["critical_single"]),linear_box=lin_robust,
                nominal=max(res["center"]["critical_single"]),
                outer=max(res["outer"]["critical_single"]),single=robust,
                best=int(np.argmax(exact)),min_sites=lower,linear_sites=count(linear["sites"]),
                nominal_sites=count(res["center"]["sites"]),
                all_lb=res["outer"]["critical_all"],all_ub=res["center"]["critical_all"])


def crossing(key,scale=1.):
    """Local numerical straddle. No extrapolation to untested intervals."""
    lo,hi=10.,16.
    if not scan(lo,scale)[key]<ERR<scan(hi,scale)[key]:
        raise ArithmeticError("Missing crossing")
    for _ in range(23):
        mid=(lo+hi)/2
        if scan(mid,scale)[key]>ERR:
            hi=mid
        else:
            lo=mid
    return [lo,hi]


def fork_regression():
    from evals.fork_information import network as old
    out=[]
    for r in old.POINTS:
        f=Feeder(Tree("fork",(-1,0,0),(25.,1000*r,18.)))
        f.limit[:]=old.LIMITS[:,None]
        load=old.loads()
        s=np.pad(load,((0,0),(1,0),(0,0)))
        post=np.pad(old.apply(load,12000.),((0,0),(0,0),(1,0),(0,0)))
        m=f.evaluate(s,np.zeros_like(s),post,np.zeros_like(post))
        v,i=old.flow(load,r)
        pts=[]
        for bus in range(3):
            y=m["center"][:,3*bus:3*bus+3]
            pts.append(count(design(y,np.zeros_like(y),m["actual"],ERR)["tests"]))
        diff=float(abs(m["center"]-abs(v).reshape(3,-1)/E).max())
        if diff>1e-11 or not np.array_equal(m["actual"],old.safe(*old.flow(old.apply(load,12000.),r))):
            raise AssertionError("Fork regression failed")
        out.append(dict(R=r,tests=pts,delta_pu=diff))
    return out


def write_csv(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as h:
        writer=csv.DictWriter(h,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    records=[example(t) for t in CASES]
    rows=[]
    for item in records:
        a,b=item["outer"],item["center"]
        rows.append(dict(case=item["tree"]["name"],R_shared_mohm=item["shared_R_mohm"],
                         **{k:json.dumps(v) for k,v in item["intervals"].items()},
                         placement=json.dumps(a["sites"]),one_lower=max(a["critical_single"]),
                         one_upper=max(b["critical_single"]),all_lower=a["critical_all"],
                         all_upper=b["critical_all"],one_exact=max(item["single_exact"] or [None]),
                         selected_tests=json.dumps(a["on_sites"])))
    write_csv("configurations.csv",rows)
    table=[scan(r) for r in np.arange(1,43.01,.25)]
    write_csv("sweep.csv",table)
    roots={k:crossing(k) for k in ("linear","linear_box","nominal","outer","single")}
    sensitivity={str(scale):crossing("single",scale) for scale in (0,.5,1,1.5)}
    old=fork_regression()
    data=dict(eps=ERR,modes=PAIRS,records=records,crossings=roots,
              uncertainty_scale=sensitivity,old=old)
    (OUT/"results.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    print(roots,sensitivity,old)
    print("All cases",len(rows),"grid",len(table),"linear wrong",
          sum(x["min_sites"]!=x["linear_sites"] for x in table))
    print("current",[(x["tree"]["name"],x["current_1A"]["outer"]["sites"]) for x in records])


if __name__=="__main__":
    main()
