"""Policy selection and state-weighted, verification-aware evaluation."""
from __future__ import annotations

import argparse
import csv
from collections import Counter

import numpy as np

from evals.phase_jepa.data import POWERS,read,digest
from .build import load,write
from .grids import OUT

CONSTRAINTS=("undervoltage","overvoltage","line_thermal","unbalance")


def continuous(available):
    """Highest power whose entire interval from zero is serviceable."""
    bad=np.flatnonzero(~np.asarray(available,dtype=bool))
    if len(bad) and bad[0]==0:
        return 0
    return int(POWERS[bad[0]-1]) if len(bad) else int(POWERS[-1])


def decision(group,policy,data,model,cutoff):
    """A prediction-only interface. Even a missing truth cache must be harmless."""
    sl=slice(policy["start"],policy["stop"])
    if model is None:  # separate label oracle
        scores=np.where(data["common"][sl].all(-1),1.,-1.)
    else:
        scores=data["score_"+model][sl].min(axis=-1)
    pred=scores>=cutoff
    claimed=pred.any(axis=-1).all(axis=0)
    return dict(scores=scores,pred=pred,claimed_kw=continuous(claimed),claimed_by_power=claimed)


def choose_learned(group,data,model,cutoff):
    options=[(p,decision(group,p,data,model,cutoff)) for p in group["policies"]]
    return min(options,key=lambda x:(-x[1]["claimed_kw"],x[0]["bit_cost"],x[0]["family"]))


def fixed_policy(group,sensor):
    base=next(p for p in group["policies"] if p["family"]=="none")
    if sensor is None:
        return base
    choices=[base]
    for p in group["policies"]:
        for implementation in p["implementations"]:
            if implementation["sensor"]==sensor:
                choices.append({**p,**implementation})
    return min(choices,key=lambda p:(p["mse"][sensor],p["bit_cost"],p["family"]))


def choose_fixed(group,data,model,cutoff,sensor):
    policy=fixed_policy(group,sensor)
    return policy,decision(group,policy,data,model,cutoff)


def choose_risk(group,data,model,cutoff):
    """Rank realizable partitions before seeing a bit. No access to after labels."""
    def candidate(p):
        d=decision(group,p,data,model,cutoff)
        pred=d["pred"]
        r=data["risk"][p["start"]:p["stop"]]
        mass=np.array([len(c)/3 for c in p["cells"]])[:,None,None]
        # Common violation proxy uses a maximum, without assuming independent heads.
        unsafe=r[...,:4].max(-1)
        leaks=(mass*pred*(r[...,4]+r[...,5])).sum()
        error=(mass*np.where(pred,unsafe,1-unsafe)).sum()
        robust=continuous((pred & (unsafe<.5)).any(-1).all(0))
        utility=robust-10*leaks-2*error
        d.update(estimated_leaks=float(leaks),estimated_error=float(error),utility=float(utility))
        return p,d
    return min(map(candidate,group["policies"]),
               key=lambda x:(-x[1]["utility"],x[0]["bit_cost"],x[0]["family"]))


def choose_oracle(group,data):
    return choose_learned(group,data,None,0.)


def make_record(group,index,policy,d,data,method):
    common=data["common"][policy["start"]:policy["stop"]].all(-1)
    potential=continuous(common.any(-1).all(0))
    cells=len(policy["cells"])
    truth=np.empty((3,60,3),dtype=bool)
    pred=np.empty((3,60,3),dtype=bool)
    scores=np.empty((3,60,3),dtype=float)
    for c,members in enumerate(policy["cells"]):
        truth[members]=common[c]
        pred[members]=d["pred"][c]
        scores[members]=d["scores"][c]
    tp=int((pred&truth).sum()); fp=int((pred&~truth).sum())
    fn=int((~pred&truth).sum()); tn=int((~pred&~truth).sum())
    exact=pred==truth
    individual=data["state"][group["state_index"]].all(axis=-1)
    leaks={}
    for i,name in enumerate(CONSTRAINTS):
        unsafe=~data["state"][group["state_index"]][...,i]
        violations=int(unsafe.sum())
        admitted=int((pred&unsafe).sum())
        leaks[name]=dict(violations=violations,admitted=admitted)
    has=pred.any(axis=-1)
    action=np.argmax(np.where(pred,scores,-np.inf),axis=-1)
    safe=np.take_along_axis(individual,action[...,None],axis=-1)[...,0]
    served_by_power=(pred&truth).any(axis=-1).all(axis=0)
    served=continuous(served_by_power)
    forced_served=continuous((has&safe).all(axis=0))
    return dict(group=index,key=list(group["key"]),feeder=group["key"][0],method=method,
                family=policy["family"],sensor=policy["sensor"],cut=policy["cut"],cells=cells,
                bit_cost=float(np.mean(policy["bits"])),bits=list(policy["bits"]),
                tp=tp,fp=fp,fn=fn,tn=tn,exact_n=int(exact.size//3),exact_correct=int(exact.all(axis=-1).sum()),
                forced_n=int(has.sum()),forced_unsafe=int((has&~safe).sum()),empty_n=int((~has).sum()),
                potential_kw=potential,claimed_kw=d["claimed_kw"],served_kw=served,
                forced_served_kw=forced_served,
                overclaim_kw=max(d["claimed_kw"]-served,0),lost_kw=max(potential-served,0),
                unsupported_claims=int((d["claimed_by_power"]&~served_by_power).sum()),
                all_selected=int(pred.all(-1).sum()),empty_truth=int((~truth.any(-1)).sum()),
                empty_leaked=int((has&~truth.any(-1)).sum()),
                estimated_leaks=d.get("estimated_leaks"),estimated_error=d.get("estimated_error"),
                utility=d.get("utility"),leaks=leaks)


def ratio(a,b):
    return float(a/b) if b else 0.


def metrics(records):
    total=sum(r["tp"]+r["fp"]+r["fn"]+r["tn"] for r in records)
    fp=sum(r["fp"] for r in records); fn=sum(r["fn"] for r in records)
    tp=sum(r["tp"] for r in records); tn=sum(r["tn"] for r in records)
    result=dict(groups=len(records),n=total,fp=fp,fn=fn,tp=tp,tn=tn,
                error=ratio(fp+fn,total),wrong_share=ratio(fp,fp+tp),miss=ratio(fn,fn+tp),
                false_accept_rate=ratio(fp,fp+tn),
                exact=ratio(sum(r["exact_correct"] for r in records),sum(r["exact_n"] for r in records)),
                empty_rate=ratio(sum(r["empty_n"] for r in records),180*len(records)),
                forced_unsafe=ratio(sum(r["forced_unsafe"] for r in records),sum(r["forced_n"] for r in records)),
                forced_coverage=ratio(sum(r["forced_n"] for r in records),180*len(records)))
    for name in ("bit_cost","potential_kw","claimed_kw","served_kw","forced_served_kw","overclaim_kw","lost_kw"):
        result[name]=float(np.mean([r[name] for r in records]))
    for k in ("all_selected","empty_truth","empty_leaked"):
        result[k]=sum(r[k] for r in records)
    result["unsupported_claims"]=int(sum(r["unsupported_claims"] for r in records))
    result["constraint_leaks"]={}
    for name in CONSTRAINTS:
        violations=sum(r["leaks"][name]["violations"] for r in records)
        admitted=sum(r["leaks"][name]["admitted"] for r in records)
        result["constraint_leaks"][name]=dict(violations=violations,admitted=admitted,pct=100*ratio(admitted,violations))
    result["selected_families"]=dict(Counter(r["family"] for r in records))
    return result


def summarize(records):
    result=metrics(records)
    feeders=sorted({r["feeder"] for r in records})
    result["by_feeder"]={f:metrics([r for r in records if r["feeder"]==f]) for f in feeders}
    fields=("error","wrong_share","miss","false_accept_rate","exact","empty_rate","forced_unsafe",
            "bit_cost","potential_kw","claimed_kw","served_kw","forced_served_kw","overclaim_kw","lost_kw")
    result["macro"]={name:float(np.mean([result["by_feeder"][f][name] for f in feeders])) for name in fields}
    return result


def bootstrap_compare(active,baseline,seed=20261216,repeats=2000):
    """Resample entire feeder pairs. Each retained condition has equal mass."""
    if not active or [r["key"] for r in active]!=[r["key"] for r in baseline]:
        raise ValueError("Unpaired study")
    feeders=sorted({r["feeder"] for r in active})
    groups=np.zeros((len(feeders),3))
    for a,b in zip(active,baseline,strict=True):
        groups[feeders.index(a["feeder"])]+=[a["served_kw"]-b["served_kw"],
                b["fp"]+b["fn"]-a["fp"]-a["fn"],1]
    sample=np.random.default_rng(seed).integers(len(groups),size=(repeats,len(groups)))
    totals=groups[sample].sum(1)
    ci=np.percentile(totals[:,:2]/totals[:,2:]/[1,540],[2.5,97.5],axis=0)
    ma,mb=metrics(active),metrics(baseline)
    checks=dict(capacity=bool(ci[0,0]>0),error=bool(ci[0,1]>0),
                wrong_share=ma["wrong_share"]<mb["wrong_share"],miss=ma["miss"]<=.05,
                overclaim=ma["overclaim_kw"]<=mb["overclaim_kw"],
                forced=ma["forced_served_kw"]>=mb["forced_served_kw"])
    for c in CONSTRAINTS[2:]:
        ca,cb=(m["constraint_leaks"][c] for m in (ma,mb))
        checks[c]=ca["violations"]==cb["violations"]>0 and ca["admitted"]<=cb["admitted"]
    return dict(feeders=feeders,served_gain=ma["served_kw"]-mb["served_kw"],
                error_reduction=mb["error"]-ma["error"],served_gain_ci95=ci[:,0].tolist(),
                error_reduction_ci95=ci[:,1].tolist(),checks=checks,meets=all(checks.values()))


def evaluate(split,best_fixed_sensor=None,save=True):
    from .risk import WEIGHTS,predictions
    if split=="fresh_risk":
        from .freeze import verify
        verify()
        locked=read(OUT/"lock.json")["best_fixed_sensor"]
        if best_fixed_sensor not in (None,locked):
            raise ValueError("Fixed control differs from sealed baseline")
        best_fixed_sensor=locked
    if split=="cal" and save and (OUT/"lock.json").exists():
        raise RuntimeError("Calibration is sealed")
    meta,data=load(split)
    cuts=read(OUT/"calibration.json")
    cuts["guard"]={"cutoff":read(OUT/"risk.json")["guard_cut"]}
    inputs={k:v for k,v in data.items() if k.startswith("score_")}
    with np.load(WEIGHTS,allow_pickle=False) as z:
        inputs.update(predictions(meta,inputs,z["coef"]))
    records=[]
    random=np.random.default_rng(97129)
    for index,group in enumerate(meta["groups"]):
        jobs=[("oracle",None,"oracle"),("no_bit_local","local",None),
              ("fixed_a_heads","heads",0),("fixed_a_local","local",0),
              ("fixed_b_local","local",1),("fixed_c_local","local",2),
              ("spread_local","local",group["spread_sensor"]),
              ("random_local","local",int(random.integers(3))),
              ("active_physics","physics","active"),("active_heads","heads","active"),
              ("active_local","local","active"),("risk_local","local","risk"),
              ("active_guard","guard","active"),("risk_guard","guard","risk")]
        if best_fixed_sensor is not None:
            jobs.extend([("best_fixed_local","local",best_fixed_sensor),
                         ("best_fixed_guard","guard",best_fixed_sensor)])
        for method,model,selector in jobs:
            if method=="oracle":
                policy,d=choose_oracle(group,data)
            elif selector in ("active","risk"):
                chooser=choose_risk if selector=="risk" else choose_learned
                policy,d=chooser(group,inputs,model,cuts[model]["cutoff"])
            else:
                policy,d=choose_fixed(group,inputs,model,cuts[model]["cutoff"],selector)
            record=make_record(group,index,policy,d,data,method)
            record["requested_sensor"]=selector if isinstance(selector,int) else policy["sensor"]
            records.append(record)
    methods=sorted({r["method"] for r in records})
    by_method={m:[r for r in records if r["method"]==m] for m in methods}
    result=dict(split=split,groups=len(meta["groups"]),models=cuts,
                methods={name:summarize(by_method[name]) for name in methods})
    pairs=[("risk_local","active_local"),("risk_guard","active_guard"),
           ("risk_guard","active_local"),("risk_guard","risk_local")]
    if best_fixed_sensor is not None:
        pairs.extend([("risk_local","best_fixed_local"),("active_local","best_fixed_local"),
                      ("risk_guard","best_fixed_guard"),("risk_guard","best_fixed_local")])
    result["comparisons"]={a+"_vs_"+b:bootstrap_compare(by_method[a],by_method[b]) for a,b in pairs}
    if split=="fresh_risk":
        result["lock"]=digest(OUT/"lock.json")
        result["meets"]=all(result["comparisons"]["risk_local_vs_"+b]["meets"]
                            for b in ("best_fixed_local","active_local"))
    if save:
        write(OUT/(split+"_results.json"),result)
        with (OUT/(split+"_blocks.csv")).open("w",newline="",encoding="utf-8-sig") as f:
            fields=["group","feeder","method","family","requested_sensor","sensor","cut","bits","bit_cost","utility","estimated_error","estimated_leaks","potential_kw","claimed_kw",
                    "served_kw","forced_served_kw","overclaim_kw","lost_kw","fp","fn","tp","tn","forced_n","forced_unsafe"]
            writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
            writer.writeheader(); writer.writerows(records)
    return result,records


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=("cal","test","fresh","fresh_risk"))
    args=parser.parse_args()
    fixed=None
    if args.split!="cal":
        fixed=read(OUT/"lock.json")["best_fixed_sensor"]
    result,_=evaluate(args.split,fixed)
    for name,m in result["methods"].items():
        print(name,"served",round(m["served_kw"],3),"error",round(100*m["error"],4),
              "wrong",round(100*m["wrong_share"],4),"miss",round(100*m["miss"],4),
              "bits",round(m["bit_cost"],4),flush=True)


if __name__=="__main__":
    main()
