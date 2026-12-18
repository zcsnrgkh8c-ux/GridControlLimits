"""First-contact capacities for a finite historical uncertainty set."""
from dataclasses import replace
import numpy as np
from .feeders import Circuit, HOURS, read_data


def networks():
    for area in HOURS:
        data,skipped=read_data(area)
        seen=0
        for net in data:
            if not 15<=net.has_load.sum()<=60:
                continue
            if not (Circuit(net).reserve(net.powers)>0).all():
                continue
            yield net
            seen+=1
            if seen==8:
                break
        if seen!=8:
            raise ValueError((area,seen))


def model(net):
    active=net.has_load.copy()
    active[0]=True
    return Circuit(replace(net,has_load=active))


def sites(c,net,style):
    ids=np.flatnonzero(net.has_load)
    if style=="remote":
        r=c.paths[ids]@(net.z[:,0]+net.z[:,3]).real
        return ids[[r.argmax()]]
    if style=="spread":
        return ids
    if style=="head":
        return np.array([0])
    raise ValueError(style)


def add(net,ids,action,power,hours=None):
    s=(net.powers if hours is None else net.powers[hours]).copy()
    s[:,ids,action]+=np.broadcast_to(power,(len(s),))[:,None]*1000/len(ids)
    return s


def capacities(c,net,ids,a):
    """Bracket the boundary and independently sample the interior on each ray."""
    hours=len(net.powers)
    hi=np.zeros(hours)
    lo=np.zeros_like(hi)
    z=abs(c.paths[ids]@(net.z[:,a]+net.z[:,3])+c.src_z).max()
    # Small initial step on electrically long laterals keeps the solver on the high branch.
    trial=min(.36*net.kva,4./max(z,.00001))
    searching=np.ones(hours,dtype=bool)
    for _ in range(30):
        which=np.flatnonzero(searching)
        if not len(which):
            break
        hi[which]=trial
        good=c.reserve(add(net,ids,a,trial,which)).min(1)>0
        if not good.all():
            searching[which[~good]]=False
        lo[which[good]]=trial
        trial*=1.32
    if searching.any():
        raise ArithmeticError("No upper bracket")
    for _ in range(25):
        mid=(hi+lo)/2
        ok=c.reserve(add(net,ids,a,mid)).min(1)>0
        lo,hi=np.where(ok,mid,lo),np.where(ok,hi,mid)
    rl=c.reserve(add(net,ids,a,lo))
    rh=c.reserve(add(net,ids,a,hi))
    if not ((rl.min(1)>0).all() and (rh.min(1)<=0).all() and (hi-lo).max()<.00002):
        raise ArithmeticError("Invalid bracket")
    for frac in np.arange(1,10)/10:
        if not (c.reserve(add(net,ids,a,lo*frac)).min(1)>0).all():
            raise ArithmeticError("Non-prefix safety")
    return lo,hi,rh.argmin(1)


def solve_case(c,net,style):
    ids=sites(c,net,style)
    lo,hi,reason=[np.stack(w,axis=1) for w in zip(*[capacities(c,net,ids,a) for a in (0,1)])]
    return dict(lo=lo,hi=hi,reason=reason,ids=ids)
