"""Exact over the specified closed sensor boxes and finite load library."""
from itertools import product
import numpy as np
from evals.spacetime_information.prepare import OUT as PREVIOUS
from evals.spacetime_information.stress import fork
from .data import decide, old, save, EPS

SAFE, FAIL, BOTH, EMPTY = 1, 2, 3, 0
NAMES = ("empty","safe","fail","mixed")


def actions(y, p, eps):
    """Return one witness per reachable action, including point contact."""
    if eps<0 or not np.isfinite(eps):
        raise ValueError("noise radius")
    y = np.asarray(y, float)
    if y.shape != (3,) or not np.isfinite(y).all():
        raise ValueError("three voltage amplitudes")
    b = p["default"]
    tr = np.asarray(p["triggers"])
    if not len(tr):
        return {b:y}
    if eps==0:
        return {decide(y,p):y}
    lo, hi = y-eps, y+eps
    left, right = np.maximum(lo,tr[:,:3]-tr[:,3:]), np.minimum(hi,tr[:,:3]+tr[:,3:])
    live = (left<=right).all(1)
    if not live.any():
        return {b:y}
    left, right = left[live], right[live]
    flipped = (left[0]+right[0])/2
    result = {1-b:flipped}
    if ((left==lo).all(1)&(right==hi).all(1)).any():
        return result
    # Complement of a finite union of closed boxes is relatively open.
    # A nonempty complement contains an open grid cell of the observation box.
    grid = []
    for j in range(3):
        cuts = np.unique(np.r_[lo[j],left[:,j],right[:,j],hi[j]])
        grid.append((cuts[1:]+cuts[:-1])/2)
    for q in product(*grid):
        probe = np.asarray(q)
        if decide(probe,p)==b:
            result[b] = probe
            break
    return result


def outcome(y, p, good, eps):
    support = actions(y,p,eps)
    ans = EMPTY
    for a,v in support.items():
        if decide(v,p)!=a or abs(v-y).max()>eps+1.e-12:
            raise ArithmeticError("recheck floating-point boundary")
        ans |= SAFE if good[a] else FAIL
    return ans


def reproduce():
    cache = np.load(PREVIOUS/"signals.npz")
    result = []
    for w in old("forks"):
        p = next(z for z in old("plans") if z["name"]==w["net"] and z["style"]==w["style"])
        row = next(r for r in old("windows") if r["net"]==w["net"] and r["style"]==w["style"]
                   and r["first"]==w["start"])
        assert fork(cache[w["net"]],p,row)==w
        y = np.array(w["truth"])
        assert outcome(y,p,w["feasible"],EPS)==BOTH and len(p["triggers"])==1
        box = np.array(p["triggers"][0])
        signed = float((abs(y-box[:3])-box[3:]).max())
        result.append(dict(**w, critical=abs(signed), closed=signed>0,
                           at_center=decide(y,p), trigger=box.tolist()))
    save("counterexamples",result)
    return result


if __name__=="__main__":
    print([(r["target"],r["critical"],r["closed"]) for r in reproduce()])
