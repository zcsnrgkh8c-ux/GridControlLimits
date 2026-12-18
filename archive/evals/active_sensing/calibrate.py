"""Calibrate one global action threshold per frozen model on cal only."""
from __future__ import annotations

import numpy as np

from .build import load,write
from .grids import OUT
from .models import MODELS


def group_weights(meta,valid):
    weights=np.zeros(valid.shape,dtype=float)
    for group in meta["groups"]:
        policies=group["policies"]
        start=policies[0]["start"]; stop=policies[-1]["stop"]
        for p in policies:
            mass=np.array([len(c) for c in p["cells"]],float)
            weights[p["start"]:p["stop"]]=mass[:,None,None]
        block=weights[start:stop]
        count=block[valid[start:stop]].sum()
        if not count:
            raise ValueError("Calibration group has no feasible action")
        block/=count
    return weights


def weighted_retain_cut(score,valid,weights):
    score=np.asarray(score)[valid]
    weight=np.asarray(weights)[valid]
    if not score.size or not np.isfinite(score).all() or not np.isfinite(weight).all() or (weight<=0).any():
        raise ValueError("Calibration needs positive weights and finite scores")
    unique,idx=np.unique(score,return_inverse=True)
    mass=np.bincount(idx,weights=weight)
    tail=np.cumsum(mass[::-1])[::-1]
    return float(unique[tail>=.95*tail[0]-1e-12][-1])


def calibrate():
    if (OUT/"lock.json").exists():
        raise RuntimeError("Calibration is sealed")
    meta,data=load("cal")
    valid=data["common"].all(axis=-1)
    weights=group_weights(meta,valid)
    result={}
    for name in MODELS:
        pooled=data["score_"+name].min(axis=-1)
        cut=weighted_retain_cut(pooled,valid,weights)
        recall=float(weights[valid&(pooled>=cut)].sum()/weights[valid].sum())
        result[name]=dict(cutoff=float(cut),recall=recall,
                          calibration_actions=int(valid.size),feasible_actions=int(valid.sum()),
                          weighting="equal_group_hidden_mass")
    result["selection"]=dict(rule="lexicographic",keys=["claimed_kw desc","bit_cost asc","family asc"],
                             candidate_bits=[0,1],seed_aggregation="mean",constraint_aggregation="min")
    write(OUT/"calibration.json",result)
    print("calibrated",{name:result[name]["cutoff"] for name in MODELS},len(meta["groups"]),"groups")
    return result


if __name__=="__main__":
    calibrate()
