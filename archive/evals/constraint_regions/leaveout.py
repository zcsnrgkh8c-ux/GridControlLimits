"""Secondary transfer check on the four older feeders with unchanged hyperparameters.

The primary synthetic test is already scored. Do not tune on this analysis.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np

from .dataset import FEEDERS, load, OUT, PARTS, read, digest
from .network import old, KINDS, fit, predict
from .train import SEEDS, check_lock, write, retain_cut
from .evaluate import performance, counts, natural

FOLDER = OUT/"leaveout"


@lru_cache(maxsize=1)
def data():
    old_cases = load("original")[0]
    support = load("dev")[0]
    cal = load("cal")[0]
    return old_cases,support,cal


def partition(held):
    original,dev,cal=data()
    fit_set = [b for b in original if b.inp.ident[0]!=held]+dev
    if {b.inp.ident[0] for b in fit_set} != (set(FEEDERS)-{held}) | PARTS["dev"]:
        raise ValueError("Unexpected training feeders")
    if any(b.inp.ident[0]==held for b in cal):
        raise ValueError("Calibration leakage")
    return fit_set,cal,[b for b in original if b.inp.ident[0]==held]


@lru_cache(maxsize=2)
def prepped(held):
    return old.prepare(partition(held)[0])


def fit_one(task):
    held,kind,seed=task
    dt=prepped(held)
    w,_=fit(dt,seed,kind)
    dest=FOLDER/f"{held}_{kind}_{seed}.npz"
    np.savez_compressed(dest,mean=dt.mean,sd=dt.sd,**w)
    return dest.name,digest(dest)


def infer(held,kind):
    wset=[]
    for seed in SEEDS:
        with np.load(FOLDER/f"{held}_{kind}_{seed}.npz",allow_pickle=False) as z:
            wset.append(dict(z))
    def run(items):
        return np.mean([np.concatenate([predict(w,p.inp,kind) for p in items]) for w in wset],0)
    _,cal,test=partition(held)
    v=run(cal).min(-1)
    cut=retain_cut(v,np.concatenate([p.allowed for p in cal]))
    return cut,run(test)


def groups_for(items):
    offset=0
    for b in items:
        n=len(b.inp.cells)
        yield dict(key=b.inp.ident,start=offset,stop=offset+n)
        offset+=n


def score():
    all_items = [b for held in FEEDERS for b in partition(held)[2]]
    if len(set(b.inp.ident for b in all_items))!=110:
        raise AssertionError("Incomplete leave-out")
    groups=list(groups_for(all_items))
    valid=np.concatenate([p.allowed for p in all_items])
    results={}
    arrays={"truth":valid}
    for kind in KINDS:
        preds,accepts=[],[]
        folds={}
        for held in FEEDERS:
            tr,cal,items=partition(held)
            cut,output=infer(held,kind)
            score=output.min(-1)
            act=score>=cut
            folds[held]=dict(cutoff=cut,train=sorted(set(b.inp.ident[0] for b in tr)),
                metrics=performance(np.concatenate([b.allowed for b in items]),act,score,list(groups_for(items))))
            preds.append(output)
            accepts.append(act)
        joined,mask=np.concatenate(preds),np.concatenate(accepts)
        arrays[kind]=joined
        arrays[kind+"_mask"]=mask
        results[kind]=dict(folds=folds,primary=performance(valid,mask,joined.min(-1),groups),
                           default=performance(valid,natural(kind,joined),joined.min(-1),groups))
        print(kind,[results[kind]["primary"][m] for m in ("wrong_share","miss","error","hard_pct")],flush=True)
    write(FOLDER/"results.json",results)
    write(FOLDER/"index.json",groups)
    np.savez_compressed(FOLDER/"predictions.npz",**arrays)


def main():
    check_lock()
    FOLDER.mkdir(exist_ok=True)
    tasks=[(f,k,s) for f in FEEDERS for s in SEEDS for k in KINDS]
    lock=FOLDER/"manifest.json"
    if not lock.exists():
        files={}
        with ProcessPoolExecutor(max_workers=8) as pool:
            for file,sha in pool.map(fit_one,tasks):
                files[file]=sha
                if len(files)%30==0:
                    print(len(files),"of",len(tasks),flush=True)
        write(lock,files)
    files=read(lock)
    assert len(files)==len(tasks) and all(digest(FOLDER/f)==value for f,value in files.items())
    score()


if __name__=="__main__":
    main()
