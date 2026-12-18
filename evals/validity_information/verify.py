"""Independent explicit-neutral OpenDSS checks and off-axis uncertainty samples."""
from itertools import product
from dataclasses import replace
import numpy as np
from gridlimits.worker import _get_dss_on_worker,_run_on_dss_thread
from evals.margin_information.dss_check import Audit
from .config import E,EPS,RHO,KAPPA,SEED,load,save,networks,model,Tube,decide
from .envelope import varied


def verify():
    plans=load("plans")
    replay=load("replay")
    audits=load("refined")
    cards=load("rules")
    pairs=load("collisions")
    dss=_get_dss_on_worker().DSS.NewContext()
    rng=np.random.default_rng(SEED+500)
    checks=[]
    examples=[]
    for net in networks():
        last=None
        def run(dr,s):
            nonlocal last,source,circuit,d
            if not np.isscalar(dr) or last!=float(dr):
                source=varied(net,dr)
                circuit=model(source)
                d=Audit(dss,source,circuit)
                last=float(dr) if np.isscalar(dr) else None
            vm,im=d.solve(s)
            v,i=circuit.solve(s[None])
            good=bool(vm.min()>.90 and vm.max()<1.10 and im.max()<source.rated)
            match=bool(v.min()>.90 and v.max()<1.10 and i[0,0].max()<source.rated)
            dv=float(abs(v[0]-vm).max())
            di=float(abs(i[0,0]-im).max())
            if not np.isfinite([di,dv]).all() or dv>1.e-7 or di>1.e-4 or good!=match:
                raise ArithmeticError((net.label,dv,di,match,good))
            checks.append((dv,di))
            return vm,good
        source=circuit=d=None
        def label(dr,s,p):
            v,initial=run(dr,s)
            good=[]
            for a in range(2):
                z=s.copy()
                z[p["node"],a]+=p["power"]
                good.append(run(dr,z)[1])
            if not initial:
                raise AssertionError("Unexpected pre-state")
            return v,good
        for p in [q for q in plans if q["name"]==net.label]:
            for rec,au in zip(replay,audits,strict=True):
                if rec["net"]!=net.label or rec["style"]!=p["style"]:
                    continue
                k=(rec["event"] or rec["n"])-1
                if rec["event"] and rec["event"]<au["rule_lo"]:
                    raise AssertionError("Event before safe prefix")
                for j in sorted({max(k-1,0),k}):
                    s=net.powers[rec["first"]+j-1]
                    v,good=label(rec["resistance"][j],s,p)
                    if good!=[bool(a) for a in rec["feasible"][j]]:
                        raise AssertionError("Replay endpoint disagrees")
                    if abs(v[p["site"]]-rec["y"][j]).max()>EPS+1.e-8:
                        raise AssertionError("Observation mismatch")
                # One independent per-conductor R sample in each window, with
                # independent bus-phase components; check both frozen and repair.
                h=int(rng.integers(rec["first"]-1,rec["last"]))
                s=net.powers[h]*rng.uniform(1-RHO,1+RHO,net.powers[h].shape)
                v,good=label(rng.uniform(0,KAPPA,net.z.shape),s,p)
                obs=v+rng.uniform(-EPS,EPS,v.shape)
                if au["status"]=="safe" and not good[decide(obs[p["site"]],p)]:
                    raise AssertionError("Counterexample against safe rule")
                if au["status"] in ("update","add"):
                    card=next(k for k in cards if (k["net"],k["style"],k["first"])==
                              (net.label,p["style"],rec["first"]))
                    x=obs[card["site"]]
                    action=int(any((x>=t["low"]).all() and (x<=t["high"]).all() for t in card["triggers"]))
                    if not good[action]:
                        raise AssertionError("Updated decoder failed")
            for hit in pairs:
                if hit["net"]!=net.label or hit["style"]!=p["style"]:
                    continue
                dims=[[0,0,0],[1,1,1]]+[v for v in product((-1,1),repeat=3) if v!=(1,1,1)]
                pair=[]
                for a,action in enumerate("AB"):
                    h=hit["hour_"+action+"_bad"]
                    case=hit["corner_"+action+"_bad"]
                    s=net.powers[h-1]*(1+RHO*np.asarray(dims[case%9]))
                    v,g=label(KAPPA*(case//9),s,p)
                    if g[a] or not g[1-a]:
                        raise AssertionError(("Wrong conflict",net.label,h,g))
                    pair.append(v)
                half=abs(pair[0]-pair[1]).max(1)/2
                if (half.max() if hit["all_nodes"] else half[p["site"]])>EPS:
                    raise AssertionError("Pair can be separated")
                examples.append(dict(**hit,source_gap=float(half[0]),full_gap=float(half.max()),
                                     selected_gap=float(half[p["site"]])))
    return dict(count=len(checks),max_pu=max(a[0] for a in checks),max_A=max(a[1] for a in checks),
                collisions=examples)


if __name__=="__main__":
    data=_run_on_dss_thread(verify)
    save("verification",data)
    print(data["count"],data["max_pu"],data["max_A"])
