"""Fit on eight feeders, calibrate on four others and seal before test generation."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np

from evals.phase_jepa import model as old
from evals.phase_jepa.data import ROOT, digest, read, OUT as PREVIOUS
from .dataset import load, support, geometry, PARTS
from .network import KINDS, fit, predict
from .circuits import OUT

HERE = Path(__file__).resolve().parent
WEIGHTS = OUT/"weights"
SEEDS = old.SEEDS
ALL = ("previous_jepa",*KINDS)
LOCK = OUT/"training_lock.json"


def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


def retain_cut(score,valid):
    """Highest cutoff that retains at least 95% of the valid calibration labels."""
    ranked = np.asarray(score)[np.asarray(valid,dtype=bool)]
    if not ranked.size or not np.isfinite(ranked).all():
        raise ValueError("Empty or invalid calibration data")
    drop = ranked.size//20
    return float(np.partition(ranked,drop)[drop])


@lru_cache(maxsize=1)
def training():
    return old.prepare(load("original")[0]+load("dev")[0])


def train_one(job):
    kind,seed = job
    t = training()
    w,log = fit(t,seed,kind)
    target = WEIGHTS/f"{kind}_{seed}.npz"
    np.savez_compressed(target,mean=t.mean,sd=t.sd,**w)
    return target.stem,log


def weight_file(kind,seed):
    if kind=="previous_jepa":
        return PREVIOUS/"checkpoints"/"new_feeders"/f"jepa_{seed}.npz"
    return WEIGHTS/f"{kind}_{seed}.npz"


def forward_panel(kind, samples):
    preds = []
    for seed in SEEDS:
        with np.load(weight_file(kind,seed),allow_pickle=False) as archive:
            w = dict(archive)
        family = "single_jepa" if kind=="previous_jepa" else kind
        preds.append(np.concatenate([predict(w,s.inp,family) for s in samples]))
    result = np.stack(preds)
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite predictions")
    return result


def provenance():
    files = [HERE/n for n in ("network.py","train.py","circuits.py","dataset.py","simulate.py","protocol.md")]
    files.extend(HERE.parent/"phase_jepa"/name for name in ("model.py","data.py"))
    files.extend(weight_file(m,s) for m in ALL for s in SEEDS)
    files.extend([OUT/"calibration.json",OUT/"fit.json",PREVIOUS/"checkpoints"/"manifest.json",
                  OUT/"cal"/"manifest.json",OUT/"dev"/"manifest.json"])
    return {f.relative_to(ROOT).as_posix():digest(f) for f in files}


def check_lock():
    if read(LOCK)["hashes"]!=provenance():
        raise RuntimeError("Training artifact drift")


def main():
    groups = [x for v in PARTS.values() for x in v]
    if len(set(groups))!=len(groups):
        raise ValueError("Feeder names overlap")
    network_shapes=geometry()
    if len(set(network_shapes.values()))!=len(network_shapes):
        raise ValueError("Synthetic graph overlap")
    if (OUT/"test").exists():
        raise RuntimeError("Use a fresh study directory before fitting")
    for seed in SEEDS:
        old_file = weight_file("previous_jepa",seed)
        previous = read(PREVIOUS/"checkpoints"/"manifest.json")
        if digest(old_file)!=previous["models"]["new_feeders/"+old_file.name]:
            raise ValueError("Mismatched old checkpoint")
    train,excluded = load("original")
    supplement,ex = load("dev")
    cal,exc = load("cal")
    if set(p.inp.ident[0] for p in train+supplement)&set(p.inp.ident[0] for p in cal):
        raise ValueError("Calibration sources are not isolated")
    WEIGHTS.mkdir(parents=True,exist_ok=False)
    logs = {}
    jobs = [(kind,seed) for seed in SEEDS for kind in KINDS]
    with ProcessPoolExecutor(max_workers=6) as workers:
        for name,log in workers.map(train_one,jobs):
            logs[name] = log
            if len(logs)%len(KINDS)==0:
                print("trained",len(logs),"of",len(jobs),flush=True)
    write(OUT/"fit.json",dict(runs=logs,training_blocks=[p.inp.ident for p in train+supplement],
          calibration_blocks=[p.inp.ident for p in cal],excluded=excluded+ex+exc,
          training=support(train+supplement),calibration=support(cal)))
    valid = np.concatenate([p.allowed for p in cal])
    cuts = {}
    for name in ALL:
        predictions = forward_panel(name,cal)
        pooled = predictions.mean(axis=0).min(axis=-1)
        cut = retain_cut(pooled,valid)
        cuts[name] = dict(cutoff=cut,seed_cutoffs=[retain_cut(p.min(axis=-1),valid) for p in predictions],
                          recall=float((pooled[valid]>=cut).mean()))
    write(OUT/"calibration.json",cuts)
    write(LOCK,dict(hashes=provenance(),seeds=SEEDS,steps=old.STEPS,python=sys.version.split()[0],
                    numpy=np.__version__,test_feeders=sorted(PARTS["test"])))
    print("Locked",digest(LOCK),flush=True)


if __name__=="__main__":
    main()
