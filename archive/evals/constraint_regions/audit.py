"""Recheck the saved cutoffs, signs, membership of each packet and decision counts."""
from collections import Counter
import numpy as np
from .dataset import load, raw, key, read, OUT, PARTS, standard, PHASES, POWERS, ACCEPT, digest
from .network import REGRESSORS, UNITS
from .train import ALL, SEEDS, LOCK, forward_panel, write, check_lock


def independent_labels(block, group):
    s=standard(block["profile"])
    rows=[]
    for members in group["cells"]:
        powers=[]
        for p in POWERS:
            candidates=[]
            for a in PHASES:
                obs=[block["states"][PHASES[h]]["after"][str(p)][a] for h in members]
                m = (min(x["vmin"] for x in obs)-s.v_min_pu,
                     s.v_max_pu-max(x["vmax"] for x in obs),
                     s.thermal_red_pct-max(x["line_pct"] for x in obs),
                     s.unbalance_short_max_pct-max(x["unbalance_pct"] for x in obs))
                ok = m[0]>=0 and m[1]>=0 and m[2]>0 and m[3]>0
                assert ok==all(x["grade"] in ACCEPT for x in obs)
                candidates.append(m)
            powers.append(candidates)
        rows.append(powers)
    return np.array(rows)


def recount(y,accept,metrics):
    allowed=int(y.sum())
    pos=int(accept.sum())
    overlap=int(y[accept].sum())
    assert pos==metrics["accepted"]
    assert allowed-overlap==metrics["fn"] and pos-overlap==metrics["fp"]
    assert y.size==metrics["n"] and overlap==metrics["tp"]
    assert int((~y.any(-1)&accept.any(-1)).sum())==metrics["unsafe_empty"]
    assert abs(np.mean((y==accept).all(axis=-1))*100-metrics["exact"])<1e-5


def validate_cutoff(logits,valid,cut):
    n=int(valid.sum())
    assert int((logits[valid]>=cut).sum())*20>=19*n
    assert int((logits[valid]>cut).sum())*20<19*n


def validate(split,cal):
    data,ex = load(split)
    targets=read(OUT/(split+"_results.json"))
    assert targets["training_lock_sha256"]==digest(LOCK)
    orders=read(OUT/(split+"_index.json"))
    assert [g["key"] for g in orders]==[list(p.inp.ident) for p in data]
    files={key(b):b for b in raw(split)}
    assert len(files)==len(orders)+len(ex)
    with np.load(OUT/(split+"_predictions.npz"),allow_pickle=False) as z:
        y=z["valid"]
        m=z["future"]
        voltage_hard=voltage_correct=0
        for g,p in zip(orders,data,strict=True):
            sl=slice(g["start"],g["stop"])
            assert sorted(i for c in g["cells"] for i in c)==[0,1,2]
            assert [list(c) for c in p.inp.cells]==g["cells"]
            expected=independent_labels(files[tuple(g["key"])],g)
            np.testing.assert_allclose(np.sinh(m[sl])*UNITS,expected,atol=1e-10)
            np.testing.assert_array_equal(y[sl],p.allowed)
            hard=p.allowed.any(-1).all(0)& ~p.allowed.all(axis=(0,2))
            chosen=p.inp.voltage.argmax(-1)
            ok=np.take_along_axis(p.allowed,chosen[...,None],axis=-1)[...,0].all(0)
            voltage_hard+=int(hard.sum())
            voltage_correct+=int((hard&ok).sum())
        cuts=read(OUT/"calibration.json")
        results={}
        for name in ALL:
            pred=forward_panel(name,data)
            np.testing.assert_allclose(pred,z[name],rtol=0,atol=1e-10)
            scores=pred.mean(0)
            record=targets["methods"][name]
            cut=cuts[name]["cutoff"]
            accept=(scores>=cut).all(-1)
            recount(y,accept,record["primary"])
            default=(scores>=0).all(-1)
            if name in REGRESSORS:
                default &= (scores[...,2:]>0).all(-1)
            recount(y,default,record["default"])
            baseline=z["single_jepa"].mean(0)[...,0]>=cuts["single_jepa"]["cutoff"]
            delta = (accept!=y).astype(int)-(baseline!=y).astype(int)
            feeder=Counter()
            for g in orders:
                feeder[g["key"][0]]+=int(delta[g["start"]:g["stop"]].sum())
            stats=record["by_feeder"]
            results[name]=dict(fewer_errors=sum(x<0 for x in feeder.values()),
                               more_errors=sum(x>0 for x in feeder.values()),
                               equal=sum(x==0 for x in feeder.values()),
                               feeder_macro_error=float(np.mean([v["error"] for v in stats.values()])),
                               fixed_errors=int(((accept==y)&(baseline!=y)).sum()),
                               introduced_errors=int(((accept!=y)&(baseline==y)).sum()))
    return dict(groups=len(orders),excluded=len(ex),candidates=y.size,voltage_correct=voltage_correct,
                hard=voltage_hard,comparison=results)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    check_lock()
    cuts=read(OUT/"calibration.json")
    cal,_=load("cal")
    fit=read(OUT/"fit.json")
    assert set(r[0] for r in fit["training_blocks"])==PARTS["original"]|PARTS["dev"]
    assert [list(p.inp.ident) for p in cal]==fit["calibration_blocks"]
    assert not (set(r[0] for r in fit["training_blocks"]) & PARTS["test"])
    y=np.concatenate([p.allowed for p in cal])
    for name in ALL:
        logits=forward_panel(name,cal)
        validate_cutoff(logits.mean(0).min(-1),y,cuts[name]["cutoff"])
        for i in range(len(SEEDS)):
            validate_cutoff(logits[i].min(-1),y,cuts[name]["seed_cutoffs"][i])
    results={split:validate(split,cal) for split in ("test","retrospective")}
    write(OUT/"audit.json",results)
    print("Verified calibration, physical margins, all scores and counts",
          [(s,r["candidates"]) for s,r in results.items()])


if __name__=="__main__":
    main()
