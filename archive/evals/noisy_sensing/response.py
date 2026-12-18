"""Short fixed-power response using pre-action phase voltages and network data only."""
import numpy as np
from voltpilot.engine import OpenDSSEngine, _get_dss_on_worker, _run_on_dss_thread
from evals.graph_regions.physics import ev,unpack,Q,ROT
from evals.phase_jepa.data import PHASES,POWERS,standard

STEPS=4


def response(c,bus,std):
    """Only grounded wye, three-phase synthetic feeders with constant PQ loads."""
    order=[s.lower() for s in c.YNodeOrder]
    n=len(order)
    refs=np.array([[order.index(f"{b.lower()}.{a}") for a in (1,2,3)] for b in c.AllBusNames])
    v0=unpack(c.YNodeVarray)
    y=unpack(c.SystemY).reshape((n,n),order="F")
    base=np.empty(n)
    for b,idx in zip(c.AllBusNames,refs,strict=True):
        c.SetActiveBus(b)
        base[idx]=1000*float(c.ActiveBus.kVBase)
    if not np.all(base>0):
        raise ValueError("No phase base")
    # Strip shunt equivalents and anchor the perturbation to the observed state.
    load=np.zeros(n,complex)
    loads=c.Loads
    i=loads.First
    while i:
        elem=c.ActiveCktElement
        nodes=np.asarray(elem.NodeRef,dtype=int)
        if nodes[-1]!=0 or np.any(nodes[:-1]<=0) or loads.IsDelta or loads.Model!=1:
            raise ValueError("Expected grounded-wye constant-power load")
        idx=nodes[:-1]-1
        prim=unpack(elem.Yprim).reshape((len(nodes),len(nodes)),order="F")
        y[np.ix_(idx,idx)]-=prim[:-1,:-1]
        load[idx]+=unpack(elem.Powers)[:-1]*1000
        i=loads.Next
    z=np.linalg.inv(y)
    add=np.zeros((len(POWERS)*3,n),complex)
    for a in range(3):
        add[a::3,order.index(f"{bus.lower()}.{a+1}")]=np.asarray(POWERS)*1000*(1+1j*Q)
    current=load/v0
    v=np.broadcast_to(v0,add.shape)
    for _ in range(STEPS):
        delta=np.conj(current-(load+add)/v) @ z.T
        next_v=v0+delta
        change=(np.abs(next_v-v)/base).max(-1)
        v=next_v
    mag=np.abs(v)/base
    u=v[:,refs]
    neg=100*np.abs(u[...,0]+ROT**2*u[...,1]+ROT*u[...,2])/np.maximum(
        np.abs(u[...,0]+ROT*u[...,1]+ROT**2*u[...,2]),1e-9)
    thermal=np.zeros(len(v))
    lines=c.Lines
    i=lines.First
    while i:
        elem=c.ActiveCktElement
        idx=np.asarray(elem.NodeRef,dtype=int)-1
        if (idx<0).any() or len(idx)!=6 or lines.NormAmps<=0:
            raise ValueError("Expected three-phase rated line")
        prim=unpack(elem.Yprim).reshape((6,6),order="F")
        amps=np.abs(v[:,idx]@prim[:3].T).max(-1)
        thermal=np.maximum(thermal,amps*100/lines.NormAmps)
        i=lines.Next
    headroom=np.stack([mag.min(-1)-std.v_min_pu,std.v_max_pu-mag.max(-1),
                       std.thermal_red_pct-thermal,std.unbalance_short_max_pct-neg.max(-1)],axis=-1)
    if not np.isfinite(headroom).all() or not np.isfinite(change).all():
        raise ArithmeticError("Nonfinite response")
    return headroom.reshape(-1,3,4),change.reshape(-1,3)


def estimate(ident,profile,before):
    name,bus,scale,kw=ident
    std=standard(profile)
    engine=OpenDSSEngine()
    def worker():
        result=[]
        for h,phase in enumerate(PHASES):
            snap=engine.run_power_flow(name,std,scale,[ev(bus,scale,kw,phase)],save_snapshot=False)
            if not snap.converged or snap.compliance.grade!=before[h]["grade"]:
                raise ValueError("Pre-action state drift")
            c=_get_dss_on_worker().DSS.ActiveCircuit
            c.SetActiveBus(bus)
            np.testing.assert_allclose(c.ActiveBus.puVmagAngle[::2],before[h]["vabc"],atol=1e-7,rtol=0)
            result.append(response(c,bus,std))
        margins,change=zip(*result)
        return np.stack(margins),np.stack(change)
    return _run_on_dss_thread(worker)
