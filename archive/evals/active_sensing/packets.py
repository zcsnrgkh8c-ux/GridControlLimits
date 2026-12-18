"""Measurement partitions and packet construction from pre-action data only."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from evals.constraint_regions.network import satisfies
from evals.graph_regions.features import messages
from evals.graph_regions.physics import approx
from evals.phase_jepa.data import ACCEPT, PHASES, POWERS, Inputs, Panel, key, margins, standard


@dataclass(frozen=True)
class Policy:
    family: str
    sensor: int | None
    cut: float | None
    cells: tuple
    bits: tuple
    implementations: tuple = ()

    @property
    def bit_cost(self):
        return float(np.mean(self.bits))

    def json(self):
        return dict(family=self.family,sensor=self.sensor,cut=self.cut,
                    cells=[list(c) for c in self.cells],bits=list(self.bits),bit_cost=self.bit_cost,
                    implementations=[dict(family=f,sensor=q,cut=t) for f,q,t in self.implementations])


def head_cells(before):
    bins=defaultdict(list)
    for i,o in enumerate(before):
        head=tuple(round(o[k]/d) for k,d in zip(("p","q","head_v"),(5,5,.001)))
        bins[head].append(i)
    return tuple(sorted(tuple(v) for v in bins.values()))


def validate_cells(cells):
    if not cells or any(not c for c in cells):
        raise ValueError("Empty measurement cell")
    flat=[i for c in cells for i in c]
    if sorted(flat)!=[0,1,2] or any(tuple(sorted(c))!=tuple(c) for c in cells):
        raise ValueError("Cells must be an ordered partition of the three states")
    if tuple(sorted(tuple(c) for c in cells))!=tuple(cells):
        raise ValueError("Cell order is not canonical")


def bit_costs(base,cells):
    owner={state:i for i,c in enumerate(cells) for state in c}
    bits=[0,0,0]
    for group in base:
        if len({owner[i] for i in group})>1:
            for i in group:
                bits[i]=1
    return tuple(bits)


def policies(before):
    """Enumerate zero-bit and all useful adjacent-midpoint one-bit partitions."""
    base=head_cells(before)
    validate_cells(base)
    result=[Policy("none",None,None,base,(0,0,0))]
    seen={base:0}
    for sensor in range(3):
        v=np.array([o["vabc"][sensor] for o in before])
        values=sorted(set(v))
        for rank,(lo,hi) in enumerate(zip(values,values[1:])):
            cut=(lo+hi)/2
            bins=defaultdict(list)
            for i,o in enumerate(before):
                head=tuple(round(o[k]/d) for k,d in zip(("p","q","head_v"),(5,5,.001)))
                bins[(head,v[i]>=cut)].append(i)
            cells=tuple(sorted(tuple(vv) for vv in bins.values()))
            validate_cells(cells)
            if cells==base:
                continue
            policy=Policy(f"{PHASES[sensor]}{rank}",sensor,float(cut),cells,bit_costs(base,cells))
            # Identical information is one candidate, irrespective of which sensor realizes it.
            realization=(policy.family,sensor,policy.cut)
            if cells in seen:
                i=seen[cells]
                result[i]=replace(result[i],implementations=result[i].implementations+(realization,))
            else:
                seen[cells]=len(result)
                result.append(replace(policy,implementations=(realization,)))
    return result


def mse_choice(candidates,before,sensor):
    """Minimum pre-action voltage MSE within a fixed sensor family."""
    v=np.array([o["vabc"][sensor] for o in before])
    def loss(p):
        return sum(len(c)*np.var(v[list(c)]) for c in p.cells)
    usable=[candidates[0]]
    for p in candidates:
        for family,q,t in p.implementations:
            if q==sensor:
                usable.append(replace(p,family=family,sensor=q,cut=t))
    return min(usable,key=lambda p:(loss(p),p.bit_cost,p.family))


def spread_choice(candidates,before):
    v=np.array([o["vabc"] for o in before])
    sensor=max(range(3),key=lambda s:(float(np.var(v[:,s])),-s))
    return mse_choice(candidates,before,sensor)


def random_choice(candidates,before,index):
    return mse_choice(candidates,before,index%3)


def find_cells(candidates,cells):
    return next(p for p in candidates if p.cells==cells)


def build_inputs(ident,before,profile,cells,powers=POWERS):
    """Equivalent to the frozen packet builder, with an explicit information partition."""
    validate_cells(cells)
    _,_,scale,kw=ident
    std=standard(profile)
    v=np.array([o["vabc"] for o in before])
    rel=v-v.mean(axis=1,keepdims=True)
    headroom=np.stack([margins(o,std) for o in before])
    dv=(v-v.mean(axis=0))/.02
    dm=headroom-headroom.mean(axis=0)
    power=np.asarray(powers,dtype=float)[:,None]
    ratio=power/kw
    p=power/300
    xx,currents,voltage,ridge=[],[],[],[]
    for c in cells:
        idx=list(c)
        low=headroom[idx].min(axis=0)
        u,d=v[idx],rel[idx]
        voltage.append(np.broadcast_to(u.min(axis=0),(len(power),3)))
        currents.append(np.broadcast_to(np.arcsinh(low),(len(power),3,4)))
        act,legacy=[],[]
        for a in range(3):
            order=[a,(a+1)%3,(a-1)%3]
            f=np.array([len(c),scale,kw,float(a in c),*low,
                        u[:,a].min(),u[:,a].mean(),u[:,a].max(),
                        d[:,a].min(),d[:,a].mean(),d[:,a].max(),
                        d[:,order[1]].min(),d[:,order[2]].min()])
            legacy.append(np.column_stack((np.tile(f,(len(p),1)),p,p*f)))
            local=np.concatenate([(u[:,order].min(axis=0)-1)/.02,
                                  (u[:,order].max(axis=0)-1)/.02,
                                  d[:,order].mean(axis=0)/.02,
                                  dv[a,order],dm[a],[float(a in c),len(c),scale,kw/150]])
            scaled=ratio*dv[a,order]
            approximation=(u[:,order]-1)/.02+scaled[:,None,:]
            act.append(np.column_stack((np.tile(local,(len(p),1)),p,ratio,scaled,ratio*dm[a],
                       approximation.min(axis=(1,2)),approximation.max(axis=(1,2)))))
        xx.append(np.stack(act,axis=1))
        ridge.append(np.stack(legacy,axis=1))
    return Inputs(ident,cells,np.stack(xx),np.stack(currents),np.stack(voltage),np.stack(ridge))


def unrepresented_actions(block):
    """Count labels requiring constraints outside the frozen four-channel model."""
    std=standard(block["profile"])
    count=0
    for state in block["states"].values():
        for row in state.get("after",{}).values():
            for point in row.values():
                if point.get("grade") not in {"GREEN","YELLOW","RED"}:
                    continue
                four=bool(satisfies(margins(point,std)).all())
                if four!=(point["grade"] in ACCEPT):
                    count+=1
    return count


def labels_for(block,cells):
    """Worst-case cell labels plus state-wise labels for unbiased evaluation."""
    validate_cells(cells)
    future,state_future=[],[]
    for existing in PHASES:
        row=block["states"][existing]["after"]
        state_future.append(np.stack([[margins(row[str(p)][action],standard(block["profile"]))
                                      for action in PHASES] for p in POWERS]))
    state_future=np.stack(state_future)
    actual=np.array([[[block["states"][existing]["after"][str(p)][action]["grade"] in ACCEPT
                       for action in PHASES] for p in POWERS] for existing in PHASES])
    if not np.array_equal(satisfies(state_future).all(axis=-1),actual):
        raise ValueError("Unrepresented bottleneck in four-channel labels")
    for members in cells:
        future.append(state_future[list(members)].min(axis=0))
    future=np.stack(future)
    return future,state_future


def make_panel(split,block,policy,states=None):
    before=[block["states"][s]["before"] for s in PHASES]
    if any(o["grade"] not in ACCEPT for o in before):
        raise ValueError("Baseline is not eligible")
    ident=key(block)
    inp=build_inputs(ident,before,block["profile"],policy.cells)
    future,state_future=labels_for(block,policy.cells)
    if states is None:
        from .physics import pre_states
        states=pre_states(split,ident,before)
    from .physics import grid
    std=grid(split,ident[0])
    g=states[0]
    adj=g["adj"]
    if not all(np.allclose(adj,s["adj"]) and s["names"]==g["names"] for s in states):
        raise RuntimeError("Prior hypotheses have different physical connections")
    calculated=[approx(s,std) for s in states]
    base=np.stack([r[0] for r in calculated])
    physical_future=np.stack([r[1] for r in calculated])
    for i,o in enumerate(before):
        np.testing.assert_allclose(base[i].min(0),margins(o,std),rtol=0,atol=.00026)
    linear,graphs=[],[]
    for members in policy.cells:
        idx=list(members)
        h=base[idx].min(axis=0)
        y=physical_future[idx].min(axis=0)
        active=np.full((*y.shape[:2],1),g["inj"],dtype=int)
        centers=np.concatenate((y.argmin(axis=-2),active),axis=-1)
        static=np.column_stack((np.arcsinh(h),g["degree"]/4,
                                np.arange(len(adj))==g["inj"],g["mask"].mean(axis=1)))
        x=np.concatenate((np.broadcast_to(static,(*y.shape[:2],*static.shape)),
                          np.arcsinh(y),np.arcsinh(y-h)),axis=-1)
        linear.append(y.min(axis=-2))
        graphs.append(messages(x,adj,centers))
    lin=np.stack(linear)
    graph=np.stack(graphs).astype(np.float32)
    if not np.isfinite(lin).all() or not np.isfinite(graph).all():
        raise ArithmeticError("Invalid fixed-admittance features")
    panel=Panel(inp,future,satisfies(future).all(-1))
    return panel,lin,graph,state_future
