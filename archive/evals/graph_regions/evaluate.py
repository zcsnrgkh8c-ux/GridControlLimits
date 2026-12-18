"""Locked comparison: global decision errors and mechanism-specific leakage."""
import csv
import numpy as np

from evals.constraint_regions.evaluate import counts, pct, performance, evaluate_one
from evals.constraint_regions.network import satisfies, CONSTRAINTS
from evals.constraint_regions.dataset import support, PARTS
from evals.phase_jepa.data import read,digest
from .grids import OUT,DESIGN
from .features import cached
from .train import ALL,SEEDS,LOCK,verify,infer,write,prior


def index(panels):
    start=0
    for p in panels:
        end=start+len(p.inp.cells)
        yield dict(key=p.inp.ident,cells=p.inp.cells,start=start,stop=end)
        start=end


def leak_counts(truth,accepted):
    stats={}
    for i,key in enumerate(CONSTRAINTS):
        failed=~truth[...,i]
        exclusive=failed & (truth.sum(axis=-1)==3)
        fp=int((failed&accepted).sum())
        ex=int((exclusive&accepted).sum())
        stats[key]=dict(n=int(failed.sum()),admitted=fp,pct=pct(fp,failed.sum()),
                        exclusive=int(exclusive.sum()),exclusive_admitted=ex,
                        exclusive_pct=pct(ex,exclusive.sum()))
    return stats


def meets(record,base):
    now=record["primary"]
    old=base["primary"]
    return bool(now["error"]<old["error"] and now["wrong_share"] is not None
                and now["wrong_share"]<old["wrong_share"] and now["miss"]<=5
                and all(record["constraint_leaks"][c]["violations"]>0 and
                        record["constraint_leaks"][c]["admitted"]<=base["constraint_leaks"][c]["admitted"]
                        for c in CONSTRAINTS[2:]))


def evaluate(split):
    if split=="fresh":
        from .validation import verified_fresh
        panels,linear,graph,ex=verified_fresh()
    else:
        panels,linear,graph,ex=cached(split)
    groups=list(index(panels))
    actual=np.concatenate([b.allowed for b in panels])
    future=np.concatenate([b.future for b in panels])
    mask=satisfies(future)
    assert np.array_equal(mask.all(-1),actual)
    cuts=read(OUT/"cuts.json")
    data=dict(truth=actual,future=future)
    results=dict(lock=digest(LOCK),support=support(panels),excluded=ex,methods={},
                 no_eligible=sorted(set(DESIGN if split=="fresh" else PARTS["test"])-
                                    {g["key"][0] for g in groups}))
    rows=[]
    filters={}
    feeders=sorted({g["key"][0] for g in groups})
    for f in feeders:
        filters[f]=np.concatenate([np.arange(g["start"],g["stop"]) for g in groups if g["key"][0]==f])
    decisions={}
    for name in ALL:
        predicted=infer(name,panels,linear,graph)
        record,details=evaluate_one(name,panels,groups,actual,future,predicted,cuts[name])
        avg=predicted.mean(0)
        calibrated=avg>=cuts[name]["cutoff"]
        final=calibrated.all(-1)
        if name=="physics":
            raw=satisfies(linear)
            record["default"]=performance(actual,raw.all(-1),avg.min(-1),groups)
            record["heads_at_natural_cut"]={c:counts(mask[...,i],raw[...,i]) for i,c in enumerate(CONSTRAINTS)}
            # A deterministic physical proxy is one run, not five independent replications.
            record.pop("by_seed")
        record["head_calibrated"]={c:counts(mask[...,i],calibrated[...,i])
                                   for i,c in enumerate(CONSTRAINTS)}
        record["feeder_leaks"]={f:leak_counts(mask[ix],final[ix]) for f,ix in filters.items()}
        record["macro_error"]=float(np.mean([q["error"] for q in record["by_feeder"].values()]))
        if name!="physics":
            for i,seed in enumerate(SEEDS):
                chosen=predicted[i].min(-1)>=cuts[name]["seed_cutoffs"][i]
                record["by_seed"][seed]["leaks"]=leak_counts(mask,chosen)
        if name!="frozen_heads":
            ref=decisions["frozen_heads"]
            record["paired"]=dict(
                corrected=int(((ref!=actual)&(final==actual)).sum()),
                introduced=int(((ref==actual)&(final!=actual)).sum()),
                feeder_wins=sum(int((final[q]!=actual[q]).sum()<(ref[q]!=actual[q]).sum())
                                for q in filters.values()),
                feeder_losses=sum(int((final[q]!=actual[q]).sum()>(ref[q]!=actual[q]).sum())
                                  for q in filters.values()))
        for detail,group in zip(details,groups,strict=True):
            s=slice(group["start"],group["stop"])
            stat=leak_counts(mask[s],final[s])
            for c in CONSTRAINTS[2:]:
                detail[c+"_invalid"]=stat[c]["n"]
                detail[c+"_admitted"]=stat[c]["admitted"]
        rows.extend(details)
        decisions[name]=final
        results["methods"][name]=record
        data[name]=avg
        print(split,name,[record["primary"][k] for k in ("error","wrong_share","miss","hard_pct")],
              [record["constraint_leaks"][c]["pct"] for c in CONSTRAINTS[2:]],flush=True)
    baseline=results["methods"]["frozen_heads"]
    for rec in results["methods"].values():
        rec["meets"]=meets(rec,baseline)
    if split=="test":
        expected=read(prior.OUT/"test_results.json")["methods"]["heads"]["primary"]
        if baseline["primary"]!=expected:
            raise RuntimeError("Previous reference no longer reproduces")
    with (OUT/(split+"_blocks.csv")).open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(OUT/(split+"_scores.npz"),**data)
    write(OUT/(split+"_index.json"),groups)
    write(OUT/(split+"_results.json"),results)


if __name__=="__main__":
    verify()
    evaluate("fresh")
    evaluate("test")
