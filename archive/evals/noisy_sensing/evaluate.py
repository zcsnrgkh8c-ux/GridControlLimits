"""Exact noisy packet risk, with explicit common-label and individual safety metrics."""
import numpy as np
from evals.active_sensing.evaluate import CONSTRAINTS,continuous
from evals.phase_jepa.data import PHASES
from .channel import NOISE,channel
from .policy import METHODS,score_inputs,select


def record(g,p,d,before,actual,eps):
    transition=channel(before,p,eps)
    pred=d["pred"]
    mass=transition.sum(0)[:,None,None]
    # Require the candidate to work under every state compatible with the received bit.
    individual=actual.all(-1)
    common=np.stack([individual[prob>0].all(0) for prob in transition.T])
    fp=float((mass*pred*~common).sum())
    fn=float((mass*~pred*common).sum())
    tp=float((mass*pred*common).sum())
    decision=np.einsum("hc,cpa->hpa",transition,pred.astype(float))
    admitted=(decision[...,None]*~actual).sum((0,1,2))
    violations=(~actual).sum((0,1,2))
    nominal=channel(before,p,0.)
    nominal_y=np.stack([individual[prob>0].all(0) for prob in nominal.T])
    target=nominal_y[nominal.argmax(1)]
    served=continuous((pred&common).any(-1).all(0))
    claimed=continuous(pred.any(-1).all(0))
    best=np.where(pred,d["scores"],-np.inf).argmax(-1)
    first=np.take_along_axis(common,best[...,None],axis=-1)[...,0]
    forced=continuous((pred.any(-1)&first).all(0))
    return dict(key=g["key"],feeder=g["key"][0],family=p["family"],sensor=p["sensor"],cut=p["cut"],
                cells=p["cells"],bits=p["bits"],start=p["start"],stop=p["stop"],law=transition.tolist(),
                flip=float(1-(nominal*transition).sum()/3),bit_cost=p["bit_cost"],
                fp=fp,fn=fn,tp=tp,served_kw=served,claimed_kw=claimed,forced_kw=forced,
                over_kw=claimed-served,leaks=admitted.tolist(),violations=violations.tolist(),
                individual_fp=float((decision*~individual).sum()),
                nominal_errors=float(np.where(target,1-decision,decision).sum()))


def totals(records):
    def total(k):
        return sum(r[k] for r in records)
    n=540*len(records)
    fp,fn,tp=[total(k) for k in ("fp","fn","tp")]
    if tp+fn<=0 or tp+fp<=0:
        raise ValueError("Empty denominator")
    m=dict(groups=len(records),n=n,fp=fp,fn=fn,tp=tp,error=(fp+fn)/n,
           miss=fn/(tp+fn),wrong_share=fp/(fp+tp),nominal_error=total("nominal_errors")/n,
           individual_fp=total("individual_fp"))
    for k in ("served_kw","claimed_kw","forced_kw","over_kw","flip","bit_cost"):
        m[k]=total(k)/len(records)
    for k in ("leaks","violations"):
        m[k]=np.sum([r[k] for r in records],axis=0).tolist()
    return m


def summarize(records):
    m=totals(records)
    m["feeders"]={f:totals([r for r in records if r["feeder"]==f])
                  for f in sorted({r["feeder"] for r in records})}
    m["failed"]=[f for f,x in m["feeders"].items() if x["miss"]>=.05]
    m["worst"]=max(x["miss"] for x in m["feeders"].values())
    return m


def compare(a,b):
    if a["feeders"].keys()!=b["feeders"].keys():
        raise ValueError("Unpaired feeders")
    pairs=[]
    for f,x in a["feeders"].items():
        y=b["feeders"][f]
        if x["n"]!=y["n"]:
            raise ValueError("Unpaired cases")
        pairs.append([x["groups"], x["groups"]*(x["served_kw"]-y["served_kw"]),
                      x["groups"]*(y["error"]-x["error"])])
    sample=np.random.default_rng(1712).integers(len(pairs),size=(4000,len(pairs)))
    sums=np.asarray(pairs)[sample].sum(1)
    ci=np.percentile(sums[:,1:]/sums[:,0:1],[2.5,97.5],axis=0)
    checks=dict(per_feeder=not a["failed"],capacity=a["served_kw"]>=b["served_kw"]-1e-9,
                error=a["error"]<=b["error"]+1e-12,low_error=a["error"]<.01,
                individual=a["individual_fp"]<=b["individual_fp"]+1e-9)
    for j,name in enumerate(CONSTRAINTS):
        checks[name]=a["leaks"][j]<=b["leaks"][j]+1e-9
    return dict(gain=a["served_kw"]-b["served_kw"],error_drop=b["error"]-a["error"],
                gain_ci=ci[:,0].tolist(),error_drop_ci=ci[:,1].tolist(),
                checks=checks,passed=all(checks.values()))


def evaluate(meta,data,ctx,source):
    inputs=score_inputs(meta,data,ctx)
    traces={};results={}
    for eps in NOISE:
        records={k:[] for k in METHODS}
        for i,g in enumerate(meta["groups"]):
            b=source[tuple(g["key"])]
            before=[b["states"][h]["before"] for h in PHASES]
            decisions=select(g,before,inputs,eps)
            for name,(p,d) in decisions.items():
                r=record(g,p,d,before,data["state"][i],eps)
                if name not in ("direct","jepa") and abs(r["flip"])>1e-12:
                    raise ValueError("Protected implementation crosses a bit boundary")
                records[name].append(r)
        methods={k:summarize(v) for k,v in records.items()}
        comparisons={a+"_vs_"+b:compare(methods[a],methods[b]) for a,b in [
            ("boundary","direct"),("boundary","stable"),("upper","stable"),
            ("boundary","upper"),("boundary","pq_only"),("boundary","jepa")]}
        if eps:
            comparisons["boundary_vs_clean"]=compare(methods["boundary"],results["0.0"]["methods"]["direct"])
        results[str(eps)]=dict(methods=methods,comparisons=comparisons)
        traces[str(eps)]=records
    return results,traces,inputs
