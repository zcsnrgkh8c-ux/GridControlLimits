"""Score locked models and write reproducible decision, risk and per-mechanism tables."""
from __future__ import annotations

import csv
from collections import Counter
import numpy as np

from .circuits import CONFIG, OUT
from .dataset import load, read, support, digest, PARTS
from .network import satisfies, CONSTRAINTS, REGRESSORS, UNITS
from .train import SEEDS, check_lock, LOCK, ALL, write, forward_panel, retain_cut


def pct(num,den):
    return round(100*float(num)/int(den),5) if den else None


def counts(valid,pred):
    if valid.shape!=pred.shape or valid.dtype!=bool or pred.dtype!=bool:
        raise ValueError("Matching binary action masks required")
    tp = int((valid & pred).sum())
    fp = int((~valid & pred).sum())
    fn = int((valid & ~pred).sum())
    tn = int((~valid & ~pred).sum())
    return dict(n=valid.size,tp=tp,fp=fp,fn=fn,tn=tn,accepted=tp+fp,
                wrong_share=pct(fp,tp+fp),false_accept=pct(fp,fp+tn),miss=pct(fn,tp+fn),
                error=pct(fp+fn,valid.size),coverage=pct(tp+fp,valid.size))


def performance(valid,pred,score,groups):
    info = counts(valid,pred)
    empty = ~valid.any(axis=-1)
    exact = (pred==valid).all(axis=-1)
    fp = (pred & ~valid).any(axis=-1)
    info.update(packets=empty.size,exact=pct(exact.sum(),exact.size),
                empty=int(empty.sum()),unsafe_empty=int((empty & fp).sum()),
                empty_wrong_pct=pct((empty & fp).sum(),empty.sum()),
                packets_with_invalid=int(fp.sum()))
    req = Counter()
    for entry in groups:
        ss = slice(entry["start"],entry["stop"])
        truth = valid[ss]
        top = score[ss].argmax(axis=-1)
        success = np.take_along_axis(truth,top[...,None],axis=-1)[...,0].all(axis=0)
        feasible = truth.any(axis=-1).all(axis=0)
        hard = feasible & ~truth.all(axis=(0,2))
        covered = pred[ss].any(axis=-1).all(axis=0)
        req.update(requests=len(hard),hard=int(hard.sum()),top1=int((hard&success).sum()),
                   covered=int(covered.sum()),covered_with_invalid=int((covered & fp[ss].any(axis=0)).sum()))
    info.update(req)
    info["hard_pct"] = pct(req["top1"],req["hard"])
    return info


def natural(name,raw):
    return satisfies(raw).all(axis=-1) if name in REGRESSORS else raw.min(axis=-1)>=0.


def evaluate_one(name,panels,groups,truth,future,preds,cal):
    out = preds.mean(axis=0)
    score = out.min(axis=-1)
    cutoff = cal["cutoff"]
    calibrated = score>=cutoff
    default = natural(name,out)
    diagnostic_cut = retain_cut(score,truth)
    result = {"calibration_cut":cutoff,"primary":performance(truth,calibrated,score,groups),
              "default":performance(truth,default,score,groups),
              "ranking_at_95_recall_only":counts(truth,score>=diagnostic_cut),
              "by_feeder":{},"by_seed":{},"constraint_leaks":{}}
    for i,seed in enumerate(SEEDS):
        single = preds[i].min(axis=-1)
        result["by_seed"][seed] = counts(truth,single>=cal["seed_cutoffs"][i])
    ok = satisfies(future)
    for i,label in enumerate(CONSTRAINTS):
        failed = ~ok[...,i]
        isolated = failed & ((~ok).sum(axis=-1)==1)
        result["constraint_leaks"][label] = dict(violations=int(failed.sum()),
                    admitted=int((failed&calibrated).sum()), pct=pct((failed&calibrated).sum(),failed.sum()),
                    exclusive=int(isolated.sum()),exclusive_admitted=int((isolated&calibrated).sum()),
                    exclusive_pct=pct((isolated&calibrated).sum(),isolated.sum()))
    if out.shape[-1]==4:
        decoded = satisfies(out) if name in REGRESSORS else out>=0
        result["heads_at_natural_cut"] = {c:counts(ok[...,j],decoded[...,j]) for j,c in enumerate(CONSTRAINTS)}
    if name in REGRESSORS:
        err = (out-np.sinh(future))*UNITS
        result["mae_physical_units"] = {c:float(np.abs(err[...,j]).mean()) for j,c in enumerate(CONSTRAINTS)}
    feasible_by_block = []
    for group,p in zip(groups,panels,strict=True):
        s = slice(group["start"],group["stop"])
        item = counts(truth[s],calibrated[s])
        feasible_by_block.append(dict(method=name,**dict(zip(("feeder","bus","scale","existing_kw"),
                                         p.inp.ident)),**item))
    for feeder in sorted(set(p.inp.ident[0] for p in panels)):
        which = [g for g in groups if g["key"][0]==feeder]
        select = np.concatenate([np.arange(g["start"],g["stop"]) for g in which])
        result["by_feeder"][feeder]=counts(truth[select],calibrated[select])
    return result,feasible_by_block


def score_split(split):
    panels,excluded = load(split)
    cuts = read(OUT/"calibration.json")
    valid = np.concatenate([p.allowed for p in panels])
    future = np.concatenate([p.future for p in panels])
    if not np.array_equal(valid,satisfies(future).all(axis=-1)):
        raise ValueError("Actions not reconstructed from constraint targets")
    groups,offset = [],0
    for p in panels:
        end = offset+len(p.inp.cells)
        groups.append(dict(key=p.inp.ident,cells=p.inp.cells,start=offset,stop=end))
        offset=end
    write(OUT/(split+"_index.json"),groups)
    overall = {"training_lock_sha256":digest(LOCK),"support":support(panels),"excluded":excluded,
               "no_eligible_feeders":sorted(PARTS[split]-{p.inp.ident[0] for p in panels}),"methods":{}}
    archive = dict(valid=valid,future=future)
    rows = []
    for name in ALL:
        predicted = forward_panel(name,panels)
        record,details = evaluate_one(name,panels,groups,valid,future,predicted,cuts[name])
        overall["methods"][name] = record
        archive[name]=predicted
        rows.extend(details)
        print(split,name,{k:record["primary"][k] for k in ("wrong_share","miss","error","exact","hard_pct")},flush=True)
    baseline = overall["methods"]["single_jepa"]["primary"]
    for rec in overall["methods"].values():
        trial = rec["primary"]
        rec["meets_joint_criterion"] = bool(trial["wrong_share"] is not None and
                 trial["wrong_share"] < baseline["wrong_share"] and trial["error"] < baseline["error"]
                 and trial["miss"]<=5.)
    with (OUT/(split+"_blocks.csv")).open("w",encoding="utf-8-sig",newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(OUT/(split+"_predictions.npz"),**archive)
    write(OUT/(split+"_results.json"),overall)


def main():
    check_lock()
    for name in ("test","retrospective"):
        score_split(name)


if __name__=="__main__":
    main()
