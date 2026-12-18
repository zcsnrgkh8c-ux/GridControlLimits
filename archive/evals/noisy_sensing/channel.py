"""Bounded additive error on one remote voltage reading, before quantization."""
import numpy as np
from evals.active_sensing.packets import head_cells
from evals.phase_jepa.data import PHASES

NOISE=(0.,.002,.005)


def channel(before,p,eps):
    """Exact P(decoded cell | hidden phase). Integrate uniform noise, no sampling."""
    if eps<0:
        raise ValueError("Negative noise amplitude")
    owner={h:i for i,c in enumerate(p["cells"]) for h in c}
    matrix=np.zeros((3,len(p["cells"])))
    for group in head_cells(before):
        destinations={owner[h] for h in group}
        if len(destinations)==1:
            matrix[list(group),owner[group[0]]]=1.
            continue
        if p["sensor"] is None or len(destinations)!=2:
            raise ValueError("Invalid one-bit partition")
        v=np.array([before[h]["vabc"][p["sensor"]] for h in group])
        bit=v>=p["cut"]
        mapping={b:owner[h] for h,b in zip(group,bit,strict=True)}
        if len(mapping)!=2 or any(mapping[b]!=owner[h] for h,b in zip(group,bit,strict=True)):
            raise ValueError("Cut does not realize nominal cells")
        prob=bit.astype(float) if eps==0 else np.clip(.5+(v-p["cut"])/(2*eps),0,1)
        matrix[list(group),mapping[True]]=prob
        matrix[list(group),mapping[False]]=1-prob
    if not np.allclose(matrix.sum(1),1) or not matrix.sum(0).all():
        raise ValueError("Incomplete observation law")
    return matrix


def gap(before,p):
    """Minimum distance from cut, only in head bins where a bit is transmitted."""
    return min((abs(before[h]["vabc"][p["sensor"]]-p["cut"])
                for h,cost in enumerate(p["bits"]) if cost),default=float("inf"))


def protected_group(g,before,eps):
    choices=[]
    for p in g["policies"]:
        if p["sensor"] is None:
            choices.append(p)
            continue
        # If multiple physical sensors realize a partition, maximize separation.
        options=[{**p,**impl} for impl in p["implementations"]]
        best=min(options,key=lambda x:(-gap(before,x),x["family"]))
        if gap(before,best)>eps:
            choices.append(best)
    if not choices:
        raise ValueError("Missing zero-bit fallback")
    return dict(g,policies=choices)
