"""Exploratory, training-only cross-fitting of a global logit cutoff per outer fold.

Added after the primary evaluation. Keep all primary predictions and rankings frozen.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from collections import Counter
import json
import numpy as np

from .data import OUT, FEEDERS, read, digest
from .model import ALIGN, SEEDS, fit, predict, prepare
from .train import FOLDS, EXTERNAL, original
from .evaluate import verify_manifest, add_set, set_report, restore, equal_size_set

INNER = OUT / "inner"
METHODS = ("jepa","supervised")


def inner_train(pair):
    blocks = original()
    train = [p for p in blocks if p.inp.ident[0] in pair]
    data = prepare(train)
    result = {}
    for name, strength in (("jepa", ALIGN), ("supervised",0.)):
        for seed in SEEDS:
            weights,_ = fit(data,seed,strength)
            weights.update(mean=data.mean,sd=data.sd)
            for f in FEEDERS:
                if f in pair:
                    continue
                arr = np.concatenate([predict(weights,b.inp) for b in blocks if b.inp.ident[0]==f])
                result.setdefault(name+"_"+f,[]).append(arr)
    path = INNER/("-".join(pair)+".npz")
    np.savez_compressed(path,**{k:np.mean(v,axis=0) for k,v in result.items()})
    return path.name,digest(path)


def calibration_sources(held):
    # For each inner validation feeder, the outer test feeder must be absent
    # from both its fit and its validation set.
    return {v:tuple(i for i in FEEDERS if i not in (v, held)) for v in FEEDERS if v!=held}


def cut_by_balanced_accuracy(validation):
    """Equal feeder and equal class weights. Break ties at the higher threshold."""
    xx, yy, ww = [], [], []
    for score,truth in validation:
        y = truth.ravel()
        if not (y.any() and (~y).any()):
            raise ValueError("Need examples of both classes in each calibration feeder")
        xx.append(score.ravel())
        yy.append(y)
        ww.append(np.where(y,.5/y.sum(),-.5/(~y).sum())/len(validation))
    x,w = np.concatenate(xx),np.concatenate(ww)
    order = np.argsort(-x,kind="stable")
    x = x[order]
    last = np.r_[x[:-1]!=x[1:],True]
    quality = np.r_[.5,.5+np.cumsum(w[order])[last]]
    cuts = np.r_[np.nextafter(x[0],np.inf),x[last]]
    best = np.argmax(np.round(quality,12))
    return float(cuts[best]),float(quality[best])


def inner_scores(held, method, old, groups):
    for validation,pair in calibration_sources(held).items():
        actual = [b for b in original() if b.inp.ident[0]==validation]
        y = np.concatenate([b.allowed for b in actual])
        if held==EXTERNAL:
            # Stored original predictions already excluded their own feeder.
            arr = np.concatenate([old[method][g["start"]:g["end"]] for g in groups
                                  if g["key"][0]==validation])
        else:
            name = INNER/("-".join(pair)+".npz")
            with np.load(name,allow_pickle=False) as file:
                arr = file[method+"_"+validation]
        if arr.shape != y.shape:
            raise ValueError("Score/label mismatch")
        yield arr,y


def main():
    verify_manifest()
    INNER.mkdir(exist_ok=True)
    marker = INNER/"manifest.json"
    pairs = list(combinations(FEEDERS,2))
    if not marker.exists():
        with ProcessPoolExecutor(max_workers=6) as workers:
            hashes = dict(workers.map(inner_train,pairs))
        marker.write_text(json.dumps(hashes,indent=2),encoding="utf-8")
    for name,expected in read(marker).items():
        if digest(INNER/name)!=expected:
            raise RuntimeError("Inner scores changed")
    old = restore(OUT/"original.npz")
    groups = read(OUT/"original_index.json")
    result = {}
    for method in METHODS:
        cutoffs = {}
        for held in FOLDS:
            cut,quality = cut_by_balanced_accuracy(list(inner_scores(held,method,old,groups)))
            cutoffs[held] = dict(cutoff=cut,inner_balanced_accuracy=quality,
                                 inner_train_by_validation=calibration_sources(held))
        report = {"thresholds":cutoffs}
        for section in ("original","unseen"):
            data = restore(OUT/(section+".npz"))
            by_f,matched = {},{}
            for group in read(OUT/(section+"_index.json")):
                name = group["key"][0]
                cut = cutoffs[name if section=="original" else EXTERNAL]["cutoff"]
                s = slice(group["start"],group["end"])
                y = data["truth"][s]
                pred = data[method][s]>=cut
                base = equal_size_set(data["voltage"][s],pred)
                for bucket in (name,"overall"):
                    add_set(by_f.setdefault(bucket,Counter()),y,pred)
                    add_set(matched.setdefault(bucket,Counter()),y,base)
            report[section] = {k:set_report(v) for k,v in by_f.items()}
            report[section+"_matched"] = {k:set_report(v) for k,v in matched.items()}
            print(method,section,report[section]["overall"])
        result[method] = report
    (OUT/"calibration.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
