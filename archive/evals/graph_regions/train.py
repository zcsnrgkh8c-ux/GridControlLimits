"""Freeze graph models and independent calibration before new-network simulation."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

from evals.constraint_regions import train as prior
from evals.constraint_regions.train import SEEDS,write,retain_cut
from evals.phase_jepa.data import ROOT,digest,read
from .network import MODES,old,fit,predict,physical_score
from .grids import OUT, validate_shapes, DESIGN
from .features import cached

ALL=("frozen_heads","physics",*MODES)
HERE=Path(__file__).resolve().parent
MODELS=OUT/"weights"
LOCK=OUT/"lock.json"


@lru_cache(maxsize=1)
def training():
    a,l,g,_=cached("original")
    b,r,v,_=cached("dev")
    if [list(p.inp.ident) for p in a+b]!=read(prior.OUT/"fit.json")["training_blocks"]:
        raise RuntimeError("Not the same training data or order")
    return old.prepare(a+b),np.concatenate((l,r)),np.concatenate((g,v))


def train_one(job):
    mode,seed=job
    weights,log=fit(*training(),seed,mode)
    name=f"{mode}_{seed}"
    np.savez_compressed(MODELS/(name+".npz"),**weights)
    return name,log


def infer(mode,panels,lin,graph):
    if mode=="frozen_heads":
        return prior.forward_panel("heads",panels)
    if mode=="physics":
        return np.broadcast_to(physical_score(lin),(len(SEEDS),*lin.shape))
    scores=[]
    for seed in SEEDS:
        with np.load(MODELS/f"{mode}_{seed}.npz",allow_pickle=False) as z:
            w=dict(z)
        offset=0
        groups=[]
        for b in panels:
            end=offset+len(b.inp.cells)
            groups.append(predict(w,b.inp,lin[offset:end],graph[offset:end],mode))
            offset=end
        scores.append(np.concatenate(groups))
    result=np.stack(scores)
    if not np.isfinite(result).all() or result.shape[1:]!=lin.shape:
        raise RuntimeError("Invalid scores")
    return result


def provenance():
    files=[HERE/x for x in ("protocol.md","network.py","physics.py","features.py","grids.py",
                            "simulate.py","train.py")]
    files.extend([prior.LOCK,prior.OUT/"calibration.json",OUT/"fit.json",OUT/"cuts.json"])
    files.extend(prior.weight_file("heads",s) for s in SEEDS)
    files.extend(OUT/"inputs"/(s+".json") for s in ("original","dev","cal"))
    files.extend(MODELS/f"{m}_{s}.npz" for s in SEEDS for m in MODES)
    return {f.relative_to(ROOT).as_posix():digest(f) for f in files}


def verify():
    prior.check_lock()
    if read(LOCK)["hashes"]!=provenance():
        raise RuntimeError("Weights, inputs or code drifted")


def main():
    prior.check_lock()
    shapes=validate_shapes()
    if (OUT/"fresh").exists():
        raise RuntimeError("Test feeder scores already exist. Use a clean experiment directory.")
    cal,lin,g,_=cached("cal")
    existing=read(prior.OUT/"fit.json")
    if [list(p.inp.ident) for p in cal]!=existing["calibration_blocks"]:
        raise RuntimeError("Calibration changed")
    if set(DESIGN) & {k[0] for k in existing["training_blocks"]+existing["calibration_blocks"]}:
        raise RuntimeError("Feeder overlap")
    if len(set(shapes.values()))!=12:
        raise RuntimeError("Repeated topology")
    y=np.concatenate([p.allowed for p in cal])
    MODELS.mkdir(exist_ok=False)
    logs={}
    tasks=[(m,s) for s in SEEDS for m in MODES]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for name,history in pool.map(train_one,tasks):
            logs[name]=history
            if len(logs)%4==0:
                print("trained",len(logs),flush=True)
    write(OUT/"fit.json",logs)
    cuts={}
    for mode in ALL:
        z=infer(mode,cal,lin,g)
        pooled=z.mean(axis=0).min(axis=-1)
        cut=retain_cut(pooled,y)
        cuts[mode]=dict(cutoff=cut,seed_cutoffs=[retain_cut(x.min(-1),y) for x in z],
                        recall=float((pooled[y]>=cut).mean()))
    if cuts["frozen_heads"]!=read(prior.OUT/"calibration.json")["heads"]:
        raise RuntimeError("Frozen reference did not reproduce")
    write(OUT/"cuts.json",cuts)
    write(LOCK,dict(hashes=provenance(),seeds=SEEDS,steps=old.STEPS,python=sys.version.split()[0],
          numpy=np.__version__,held_out=list(DESIGN),topologies=shapes))
    print("Locked",digest(LOCK),flush=True)


if __name__=="__main__":
    main()
