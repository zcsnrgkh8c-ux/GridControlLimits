"""Fit frozen, feeder-disjoint checkpoints. This entry point never opens the blind panel."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np

from .data import FEEDERS, OUT, SOURCE, digest, panel
from .model import ALIGN, BATCH, EMA, LATENT, LR, SEEDS, STEPS, WIDTH, fit, prepare, ridge_fit

MODELS = OUT / "checkpoints"
EXTERNAL = "new_feeders"
FOLDS = (*FEEDERS, EXTERNAL)


@lru_cache(maxsize=1)
def original():
    samples, excluded = panel()
    if len(samples)!=110 or len(excluded)!=82:
        raise ValueError("Original panel drift")
    return samples


def fold_train(all_samples, held):
    if held not in FOLDS:
        raise ValueError(held)
    selected = [s for s in all_samples if s.inp.ident[0] in FEEDERS and s.inp.ident[0] != held]
    if {s.inp.ident[0] for s in selected} != set(FEEDERS)-{held}:
        raise ValueError("Bad training split")
    return selected


def train_fold(held):
    samples = fold_train(original(),held)
    dt = prepare(samples)
    folder = MODELS/held
    folder.mkdir()
    np.savez_compressed(folder/"ridge.npz",**ridge_fit(samples))
    training = {"excluded_feeder":held,"training_blocks":[s.inp.ident for s in samples],
                "train_packet_power_count":len(dt.labels),"runs":{}}
    for seed in SEEDS:
        for name,strength in (("jepa",ALIGN),("supervised",0.)):
            weights,log = fit(dt,seed,strength)
            key = f"{name}_{seed}"
            training["runs"][key] = log
            np.savez_compressed(folder/(key+".npz"),mean=dt.mean,sd=dt.sd,**weights)
    (folder/"fit.json").write_text(json.dumps(training,indent=2,allow_nan=False),encoding="utf-8")
    return held,len(samples)


def main():
    MODELS.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=5) as pool:
        for name,count in pool.map(train_fold,FOLDS):
            print(name,count,"train blocks",flush=True)
    here = Path(__file__).parent
    manifest = dict(seeds=SEEDS,steps=STEPS,ema=EMA,alignment_weight=ALIGN,lr=LR,latent=LATENT,
                    width=WIDTH,batch=BATCH,numpy=np.__version__,python=sys.version.split()[0],
                    code={f:digest(here/f) for f in ("protocol.md","model.py","train.py","data.py","blind.py")},
                    panel={p.name:digest(p) for p in sorted((SOURCE/"raw").glob("*.json"))},
                    models={p.relative_to(MODELS).as_posix():digest(p)
                            for p in sorted(MODELS.glob("*/*")) if p.is_file()})
    (MODELS/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
