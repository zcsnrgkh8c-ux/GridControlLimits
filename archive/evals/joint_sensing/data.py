"""Pre-observation context, possible messages, and separate training targets."""
from dataclasses import dataclass
import numpy as np
from evals.phase_jepa.data import PHASES, ROOT, key, margins, standard
from evals.active_sensing import build
from evals.active_sensing.packets import labels_for
from evals.graph_regions.network import physical_score
from evals.constraint_regions.network import satisfies

OUT = ROOT / "outputs" / "research-20261217-joint"
TRAIN = ("test", "fresh", "fresh_risk")  # retired panels
SEEDS = (7,31,79,127,211)


@dataclass(frozen=True)
class Context:
    x: np.ndarray
    now: np.ndarray
    physics: np.ndarray


def context(meta, scores, priors):
    """No after, common, state or membership of the actual hidden state is needed."""
    now, extra = [], []
    for g, before in zip(meta["groups"], priors, strict=True):
        std = standard(g["profile"])
        v = np.array([o["vabc"] for o in before])
        h = np.stack([margins(o,std) for o in before])
        _,_,scale,existing = g["key"]
        for p in g["policies"]:
            for members in p["cells"]:
                now.append(physical_score(h[members].min(0)))
                row = []
                for a in range(3):
                    order = [a,(a+1)%3,(a+2)%3]
                    u = (v[members][:,order]-1)/.03
                    row.append([len(members),len(p["cells"]),a in members,scale,existing/150,
                                *u.min(0),*u.max(0),*((v[a,order]-1)/.03)])
                extra.append(row)
    phys = scores["score_physics"].astype(float)
    now = np.broadcast_to(np.array(now)[:,None,None,:],phys.shape)
    shape = phys.shape[:-1]
    power = np.broadcast_to(np.arange(1,61)[None,:,None,None]/60,(*shape,1))
    aux = np.broadcast_to(np.array(extra)[:,None],(*shape,len(extra[0][0])))
    x = np.concatenate((phys,phys-now,scores["score_local"],scores["score_heads"],
                        power,power**2,aux),axis=-1)
    if not np.isfinite(x).all():
        raise ValueError("Invalid pre-action context")
    return Context(x, now, phys)


def prepare(meta, data, source):
    before, targets, weights = [], [], []
    for g in meta["groups"]:
        b = source[tuple(g["key"])]
        before.append([b["states"][s]["before"] for s in PHASES])
        for p in g["policies"]:
            target,_ = labels_for(b,tuple(map(tuple,p["cells"])))
            targets.extend(physical_score(target))
            weights.extend(len(c)/len(g["policies"]) for c in p["cells"])
    y = np.asarray(targets)
    np.testing.assert_array_equal(satisfies(y),data["common"])
    inputs = {k:v for k,v in data.items() if k.startswith("score_")}
    return context(meta,inputs,before), y, np.asarray(weights)


def prior_panel(split):
    meta,data = build.load(split)
    source = {key(b):b for b in build.raw_blocks(split)}
    if set(source)!={tuple(g["key"]) for g in meta["groups"]}:
        raise ValueError("Incorrect prior panel")
    return meta,data,prepare(meta,data,source)
