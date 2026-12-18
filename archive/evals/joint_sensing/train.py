"""Training uses retired panels only. Cal sets a 99% retention point for all arms."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from evals.active_sensing import freeze
from evals.active_sensing.build import write
from evals.active_sensing.calibrate import group_weights
from .data import OUT, TRAIN, SEEDS, prior_panel
from .network import fit,predict,ALIGN

MODES=("direct","jepa")
RETAIN=.99


def cutoff(meta,valid,score):
    w=group_weights(meta,valid)[valid]
    x=score.min(-1)[valid]
    if not np.isfinite(x).all():
        raise ValueError("Invalid cal score")
    values,idx=np.unique(x,return_inverse=True)
    tail=np.cumsum(np.bincount(idx,weights=w)[::-1])[::-1]
    threshold=values[tail>=RETAIN*w.sum()-1e-12][-1]
    return dict(cut=float(threshold),recall=float(w[x>=threshold].sum()/w.sum()))


def train_seed(job):
    mode,seed=job
    pack=tuple(np.load(OUT/(name+".npy"),mmap_mode="r",allow_pickle=False)
               for name in ("x","now","physics","y","mass"))
    w,log=fit(pack,seed,ALIGN if mode=="jepa" else 0.)
    np.savez(OUT/f"{mode}_{seed}.npz",**w)
    return mode+"_"+str(seed),log


def ensemble(mode,ctx):
    margins=[];values=[]
    for seed in SEEDS:
        with np.load(OUT/f"{mode}_{seed}.npz",allow_pickle=False) as z:
            m,v=predict(dict(z),ctx)
        margins.append(m)
        values.append(v)
    return np.mean(margins,axis=0),np.mean(values,axis=0)


def calibration():
    meta,d,(ctx,_,_)=prior_panel("cal")
    valid=d["common"].all(-1)
    results={name:cutoff(meta,valid,d["score_"+name]) for name in ("local","physics")}
    for mode in MODES:
        results[mode]=cutoff(meta,valid,ensemble(mode,ctx)[0])
    return results


def main():
    freeze.verify()
    OUT.mkdir(exist_ok=True)
    if any(OUT.iterdir()):
        raise RuntimeError("Use an empty study directory")
    arrays={k:[] for k in ("x","now","physics","y","mass")}
    groups={}
    for split in TRAIN:
        meta,_,(ctx,y,w)=prior_panel(split)
        groups[split]=len(meta["groups"])
        for key,a in zip(arrays,(ctx.x,ctx.now,ctx.physics,y,np.repeat(w,60)),strict=True):
            arrays[key].append(a.reshape(-1,3,a.shape[-1]) if a.ndim>1 else a)
        print(split,groups[split],flush=True)
    for name,parts in arrays.items():
        np.save(OUT/(name+".npy"),np.concatenate(parts))
    with ProcessPoolExecutor(max_workers=5) as pool:
        logs=dict(pool.map(train_seed,[(m,s) for m in MODES for s in SEEDS]))
    write(OUT/"fit.json",dict(groups=groups,logs=logs))
    cuts=calibration()
    write(OUT/"cuts.json",cuts)
    print(cuts)


if __name__=="__main__":
    main()
