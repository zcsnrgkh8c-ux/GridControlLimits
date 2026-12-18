"""Frozen inference adapters. No fitting, seed selection or label access."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from evals.constraint_regions import network as heads_network
from evals.constraint_regions import train as heads_train
from evals.graph_regions import network as local_network
from evals.graph_regions import train as local_train
from evals.graph_regions.network import physical_score
from evals.phase_jepa.model import SEEDS

MODELS=("heads","local","physics")


@lru_cache(maxsize=1)
def verify_frozen():
    local_train.verify()
    return True


@lru_cache(maxsize=None)
def weights(model,seed):
    verify_frozen()
    path=(heads_train.weight_file("heads",seed) if model=="heads" else
          local_train.MODELS/f"{model}_{seed}.npz")
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def score(model,panel,linear,graph):
    """Return the pre-registered seed-mean score in packet/power/action/constraint axes."""
    if model=="physics":
        result=physical_score(linear)
    elif model not in ("heads","local"):
        raise ValueError(model)
    else:
        predictions=[]
        for seed in SEEDS:
            w=weights(model,seed)
            if model=="heads":
                pred=heads_network.predict(w,panel.inp,"heads")
            else:
                pred=local_network.predict(w,panel.inp,linear,graph,"local")
            predictions.append(pred)
        result=np.mean(predictions,axis=0)
    if result.shape!=panel.future.shape or not np.isfinite(result).all():
        raise ArithmeticError("Invalid frozen model scores")
    return np.asarray(result,dtype=np.float32)
