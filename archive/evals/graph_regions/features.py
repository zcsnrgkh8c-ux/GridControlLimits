"""Fixed electrical operators for a trainable two-hop polynomial graph convolution."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import numpy as np

from evals.phase_jepa.data import cells_for, key, PHASES, ACCEPT, digest, read, margins
from evals.constraint_regions import dataset as old
from evals.constraint_regions.train import check_lock, write
from .grids import OUT
from .physics import approx, pre_graphs, grid


def messages(x,adj,centers):
    """Gather X, AX and A²X at the five action-dependent readout buses."""
    p,a = np.indices(centers.shape[:2])
    origin = x[p[:,:,None],a[:,:,None],centers]
    return np.stack((origin,adj[centers]@x,(adj@adj)[centers]@x),axis=-2)


def build_one(job):
    split, ident, before = job
    states = pre_graphs(split,ident,before)
    std = grid(split,ident[0])
    g=states[0]
    adj=g["adj"]
    if not all(np.allclose(adj,s["adj"]) and s["names"]==g["names"] for s in states):
        raise RuntimeError("Prior hypotheses have different physical connections")
    calculated = [approx(s,std) for s in states]
    base=np.stack([r[0] for r in calculated])
    future=np.stack([r[1] for r in calculated])
    for i,b in enumerate(before):
        np.testing.assert_allclose(base[i].min(0),margins(b,std),rtol=0,atol=.00026)
    data=[]
    for members in cells_for(before):
        h = base[list(members)].min(axis=0)
        y = future[list(members)].min(axis=0)
        active = np.full((*y.shape[:2],1),g["inj"],dtype=int)
        centers=np.concatenate((y.argmin(axis=-2),active),axis=-1)
        static=np.column_stack((np.arcsinh(h),g["degree"]/4,
                                np.arange(len(adj))==g["inj"],g["mask"].mean(axis=1)))
        x=np.concatenate((np.broadcast_to(static,(*y.shape[:2],*static.shape)),
                          np.arcsinh(y),np.arcsinh(y-h)),axis=-1)
        data.append((y.min(axis=-2),messages(x,adj,centers)))
    lin=np.stack([x[0] for x in data])
    graph=np.stack([x[1] for x in data]).astype(np.float32)
    if not np.isfinite(lin).all() or not np.isfinite(graph).all():
        raise ArithmeticError("Invalid fixed-admittance features")
    stats=dict(key=ident,buses=len(adj),edges=int((adj>0).sum()//2),
               y_error=max(s["residual"] for s in states),amp_error=max(s["current_error"] for s in states))
    return lin,graph,stats


def input_jobs(split):
    if split=="fresh":
        from .simulate import raw
        reader=raw()
    else:
        reader=old.raw(split)
    for b in reader:
        before=[b["states"][s]["before"] for s in PHASES]
        if all(x["grade"] in ACCEPT for x in before):
            yield split,key(b),before


def build(split):
    folder=OUT/"inputs"
    folder.mkdir(exist_ok=True,parents=True)
    jobs=list(input_jobs(split))
    file=folder/(split+".npz")
    meta=folder/(split+".json")
    if meta.exists() or file.exists():
        raise RuntimeError("Use a separate experiment directory to regenerate "+split)
    with ProcessPoolExecutor(max_workers=5) as pool:
        results=list(pool.map(build_one,jobs))
    linear,graph,stats=zip(*results)
    np.savez_compressed(file,linear=np.concatenate(linear),graph=np.concatenate(graph))
    write(meta,dict(checksum=digest(file),blocks=stats))
    print(split,len(stats),"groups",max(x["y_error"] for x in stats),max(x["amp_error"] for x in stats),flush=True)


def cached(split):
    folder=OUT/"inputs"
    meta=read(folder/(split+".json"))
    path=folder/(split+".npz")
    if digest(path)!=meta["checksum"]:
        raise ValueError("Input cache drift")
    if split=="fresh":
        from .simulate import load
        panels,excluded=load()
    else:
        panels,excluded=old.load(split)
    if [p.inp.ident for p in panels]!=[tuple(s["key"]) for s in meta["blocks"]]:
        raise ValueError("Counterfactual panel and graph order do not match")
    with np.load(path,allow_pickle=False) as n:
        lin,graph=n["linear"],n["graph"]
    if lin.shape!=np.concatenate([p.future for p in panels]).shape or graph.shape[:3]!=lin.shape[:3]:
        raise ValueError("Wrong number of actions")
    return panels,lin,graph,excluded


if __name__=="__main__":
    check_lock()
    parser=argparse.ArgumentParser()
    parser.add_argument("splits",nargs="+",choices=("original","dev","cal","test","fresh"))
    for split in parser.parse_args().splits:
        build(split)
