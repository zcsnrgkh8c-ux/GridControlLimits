"""50 Hz modified Carson stress model. These are surrogate geometries, not asset data."""
from dataclasses import replace
import numpy as np
from .circuit import Circuit

# Nexans FR-N1X1G1 conductor data (R20 Ohm/km, typical current in air 30 C).
# The conductor sizes are proxies. See docs/physics.md for applicability.
TABLE = {10:(1.83,75),16:(1.15,100),25:(.727,127),35:(.524,158),
         50:(.387,192),70:(.268,246),95:(.193,298),120:(.153,346),
         150:(.124,395),185:(.099,450),240:(.075,538)}
MODES = ("original","coupled","rated","low","high","thermal158")


def carson(resistance,area,spacing=.30,rho=100.,freq=50.):
    """Four parallel conductors at corners of an untransposed square (m)."""
    r = np.broadcast_to(np.asarray(resistance,float),(4,))
    a = np.broadcast_to(np.asarray(area,float),(4,))
    if not np.isfinite([*r,*a,spacing,rho,freq]).all() or min(*r,*a,spacing,rho,freq)<=0:
        raise ValueError("invalid geometry or conductor")
    radius = .001*np.sqrt(a/np.pi)
    if spacing <= 2*radius.max():
        raise ValueError("overlapping conductors")
    xy = spacing*np.array([[0,1],[1,1],[1,0],[0,0]])
    gap = np.linalg.norm(xy[:,None]-xy[None],axis=2)
    np.fill_diagonal(gap,radius*np.exp(-.25))
    de = 658.37*np.sqrt(rho/freq)
    # Earth-return resistance common to all 16 entries; cancels in B' Z B.
    return np.diag(r)+np.pi**2*freq*1.e-4 + 1j*4*np.pi*freq*1.e-4*np.log(de/gap)


def build(net,mode="original",dr=0.,source=None):
    if mode not in MODES or dr<0:
        raise ValueError("unknown scenario")
    active=net.has_load.copy()
    active[0]=True
    n=replace(net,has_load=active,z=net.z+dr*net.z.real)
    pu={"low":.98,"high":1.02}.get(mode,1.) if source is None else source
    if mode=="original":
        return Circuit(n,source_pu=pu)
    primitive=np.zeros((len(n.parent),4,4),complex)
    limits=np.full((len(n.parent),4),np.inf)
    for j,L in enumerate(n.length_km):
        if not L:
            if n.z[j].any():
                raise ValueError("nonzero line has no length")
            continue
        r=net.z[j].real/L
        areas=[min(TABLE,key=lambda size:abs(TABLE[size][0]-v)) for v in r]
        primitive[j]=L*carson(r*(1+dr),areas)
        limits[j]=158. if mode=="thermal158" else [TABLE[k][1] for k in areas]
    return Circuit(n,primitive=primitive,source_pu=pu,limits=None if mode=="coupled" else limits)
