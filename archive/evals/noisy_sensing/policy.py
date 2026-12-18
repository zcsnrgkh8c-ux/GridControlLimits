"""Frozen baselines, independent one-bit design and near-limit correction."""
import numpy as np
from evals.joint_sensing import evaluate as joint
from evals.active_sensing.risk import sigmoid
from evals.phase_jepa.data import PHASES,read
from evals.graph_regions.network import RANGES
from .channel import protected_group

# Raw safety margins are pu, pu, % and % respectively.
GUARD=np.array([.00020,.00018,.12,.008])
LIMIT=.0001
BAND=.65
METHODS=("direct","jepa","stable","upper","boundary","pq_only")
CUTS=read(joint.OUT/"cuts.json")


def correct(meta,direct,response,change,cut):
    estimate=[];residual=[]
    for i,g in enumerate(meta["groups"]):
        for p in g["policies"]:
            for c in p["cells"]:
                estimate.append(response[i,c].min(0))
                residual.append(change[i,c].max(0))
    m=np.stack(estimate)
    residual=np.stack(residual)[...,None]
    if not np.isfinite(m).all() or not np.isfinite(residual).all():
        raise ValueError("Invalid correction")
    pq=2*np.arcsinh((m-GUARD)/RANGES)
    near=np.abs(direct-cut)<=BAND
    # A failed response stability check can veto an action, never rescue it.
    usable=(residual<LIMIT) | (pq<0)
    mask=near & usable
    upper=np.where(mask & (np.arange(4)==1),pq+cut,direct)
    boundary=np.where(mask,pq+cut,direct)
    return upper,boundary,pq


def score_inputs(meta,data,ctx):
    inputs=joint.inputs_for(meta,{k:v for k,v in data.items() if k.startswith("score_")},ctx)
    upper,band,pq=correct(meta,inputs["score_direct"],data["response"],
                          data["change"],CUTS["direct"]["cut"])
    inputs.update(score_upper=upper,score_boundary=band,score_pq_only=pq,
                  value_upper=inputs["value_direct"],value_boundary=inputs["value_direct"],
                  value_pq_only=pq.min(-1).max(-1)/.12)
    return inputs


def select(g,before,inputs,eps):
    safe=protected_group(g,before,eps)
    result={}
    for name in METHODS:
        model="direct" if name=="stable" else name
        cut=0. if name=="pq_only" else CUTS["jepa" if name=="jepa" else "direct"]["cut"]
        pool=g if name in ("direct","jepa") else safe
        result[name]=joint.joint_policy(pool,inputs,model,cut)
    return result
