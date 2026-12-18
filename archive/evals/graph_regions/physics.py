"""Pre-action snapshots only. Fixed-admittance response, evaluated at each candidate phase."""
from __future__ import annotations

from functools import lru_cache
import math
import os

import numpy as np

from voltpilot.engine import OpenDSSEngine, _get_dss_on_worker, _run_on_dss_thread
from voltpilot.feeders.registry import get_feeder_spec, register_custom_feeder
from voltpilot.schemas import DERModification
from voltpilot.standards import load_standard_profile
from evals.constraint_regions import circuits as previous
from evals.phase_jepa.data import PHASES, POWERS, FEEDERS
from .grids import OUT, specs

ROT = np.exp(2j*np.pi/3)
Q = math.tan(math.acos(.98))


@lru_cache(maxsize=None)
def grid(split,name):
    if name in FEEDERS:
        spec = get_feeder_spec(name)
    else:
        conf = specs(name) if split=="fresh" else previous.specs(split,name)
        spec = register_custom_feeder(staging_root=OUT/"staging"/str(os.getpid()),**conf)
    return load_standard_profile(spec.default_standard)


def ev(bus,scale,kw,phase,tag="existing"):
    return DERModification(bus=bus,kw=kw/scale,der_type="ev",phases=1,
                           node_phase=1+PHASES.index(phase),name=tag)


def unpack(raw):
    a=np.array(raw,copy=True)
    return a.view(np.complex128).reshape(-1)


def node(name):
    return name.split(".")[0].lower()


def read_grid(c, bus):
    names = [s.lower() for s in c.AllBusNames]
    lookup = {name:i for i,name in enumerate(names)}
    inj = lookup[bus.lower()]
    order = [str(x).lower() for x in c.YNodeOrder]
    nodes = {n:i+1 for i,n in enumerate(order)}
    refs = np.array([[nodes.get(f"{b}.{a}",0) for a in (1,2,3)] for b in names])
    if not refs[inj].all():
        raise ValueError("Missing phase at injection bus")
    base=[]
    for b in names:
        c.SetActiveBus(b)
        base.append(1000*float(c.ActiveBus.kVBase))
    base=np.array(base)
    if np.any(base<=0):
        raise ValueError("Missing voltage base")
    v = unpack(c.YNodeVarray)
    Y = unpack(c.SystemY).reshape((len(v),len(v)),order="F")
    rhs = np.zeros((len(v),3))
    rhs[refs[inj]-1,np.arange(3)]=1.
    z = np.linalg.solve(Y,rhs)
    residual=float(np.max(np.abs(Y @ z-rhs)))
    if residual>1e-4:
        raise ValueError(f"Invalid admittance response {residual}")
    z=np.vstack((np.zeros((1,3)),z))
    v=np.r_[0j,v]
    # For each line use the same first-terminal phase rating as the label generator.
    adjacency=np.zeros((len(names),len(names)))
    end,amp,phase_i,d_i=[],[],[],[]
    max_current_error=0.
    lines=c.Lines
    i=lines.First
    while i>0:
        elem=c.ActiveCktElement
        if elem.Enabled and elem.NumTerminals==2:
            u,t=(lookup[node(s)] for s in elem.BusNames)
            n=int(elem.NumPhases)
            r=np.asarray(elem.NodeRef,dtype=int)
            prim=unpack(elem.Yprim).reshape((len(r),len(r)),order="F")
            current=unpack(elem.Currents)[:n]
            max_current_error=max(max_current_error,float(np.max(abs(prim[:n]@v[r]-current))))
            ncond=int(elem.NumConductors)
            coupling=float(np.abs(prim[:n,ncond:]).sum()/n)
            if coupling>1e-7:
                # Cap the weight so near-ideal switches cannot dominate aggregation.
                w=coupling/(1+coupling)
                adjacency[u,t]=adjacency[t,u]=max(adjacency[u,t],w)
            if lines.NormAmps>0:
                end.append(t)
                amp.append(float(lines.NormAmps))
                phase_i.append(np.pad(current,(0,3-n)))
                d_i.append(np.pad(prim[:n]@z[r],((0,3-n),(0,0))))
        i=lines.Next
    if max_current_error>1e-3:
        raise ValueError(f"Line Yprim validation failed {max_current_error}")
    trans=c.Transformers
    i=trans.First
    while i>0:
        if c.ActiveCktElement.Enabled:
            buses=[lookup[node(b)] for b in c.ActiveCktElement.BusNames]
            for b in buses[1:]:
                if b!=buses[0]:
                    adjacency[buses[0],b]=adjacency[b,buses[0]]=1.
        i=trans.Next
    degree=adjacency.sum(axis=1,keepdims=True)
    adj=adjacency/np.maximum(degree,1e-12)
    mask=(refs>0)
    for i,name in enumerate(names):
        if name in ("sourcebus","src_110"):
            mask[i]=False
    return dict(names=names,inj=inj,adj=adj,degree=(adj>0).sum(axis=1),mask=mask,
                base=base,volts=v[refs],dv=z[refs],line_to=np.array(end),amps=np.array(amp),
                current=np.array(phase_i),di=np.array(d_i),residual=residual,
                current_error=max_current_error)


def pre_graphs(split,ident,before):
    name,bus,scale,kw=ident
    std=grid(split,name)
    engine=OpenDSSEngine()

    def worker():
        cases=[]
        for h,s in enumerate(PHASES):
            snap=engine.run_power_flow(name,std,scale,[ev(bus,scale,kw,s)],save_snapshot=False)
            if not snap.converged or snap.compliance.grade!=before[h]["grade"]:
                raise ValueError(("Initial state changed",ident,s))
            g=read_grid(_get_dss_on_worker().DSS.ActiveCircuit,bus)
            local=abs(g["volts"][g["inj"]])/g["base"][g["inj"]]
            np.testing.assert_allclose(local,before[h]["vabc"],atol=1e-7,rtol=0)
            peak=float((abs(g["current"])/g["amps"][:,None]).max()*100)
            if abs(peak-before[h]["line_pct"])>.0051:
                raise ValueError(("Inconsistent current",ident,s,peak,before[h]["line_pct"]))
            cases.append(g)
        return cases
    return _run_on_dss_thread(worker)


def unbalance(v):
    pos=v[...,0]+ROT*v[...,1]+ROT**2*v[...,2]
    neg=v[...,0]+ROT**2*v[...,1]+ROT*v[...,2]
    return np.abs(neg)/np.maximum(np.abs(pos),1e-9)*100.


def approx(g, std, powers=POWERS):
    """Compute a terminal-current sensitivity and a two-pass local injection correction."""
    v=g["volts"]
    inj=g["inj"]
    base=g["base"]
    mask=g["mask"]
    va=v[inj]
    power=np.asarray(powers)[:,None]*1000*(1+1j*Q)
    i0=-np.conj(power/va)
    v_est=va + i0*np.diag(g["dv"][inj])
    if np.min(abs(v_est)/base[inj])<.4:
        raise ValueError("Outside the linearized input domain")
    amps=-np.conj(power/v_est)
    # Result axes are power, candidate action, bus/line, physical phase.
    volts=v[None,None]+amps[:,:,None,None]*g["dv"].transpose(2,0,1)[None]
    currents=g["current"][None,None]+amps[:,:,None,None]*g["di"].transpose(2,0,1)[None]
    def physical(voltage,current):
        mag=abs(voltage)/base[:,None]
        lo=np.where(mask,mag,5.).min(-1)
        hi=np.where(mask,mag,0.).max(-1)
        neg=np.where(mask.all(axis=1),unbalance(voltage),0.)
        utilization=(abs(current).max(-1)/g["amps"])*100
        thermal=np.zeros(lo.shape)
        np.maximum.at(thermal, (...,g["line_to"]), utilization)
        return np.stack(((lo-std.v_min_pu)/.02,(std.v_max_pu-hi)/.02,
                 (std.thermal_red_pct-thermal)/30.,(std.unbalance_short_max_pct-neg)/2.),axis=-1)
    initial=physical(v,g["current"])
    future=physical(volts,currents)
    # Source-only and incomplete phase buses do not define all four bottlenecks.
    return initial,future
