"""Three physical buses F,L,N with a Thevenin source behind the fork F. SI units."""
from pathlib import Path
import numpy as np
from itertools import product

OUT=Path(__file__).resolve().parents[2]/"outputs"/"information-20261217-fork"
E=230.
K=.4
RS=.025
RN=.018
ERR=.002
LIMITS=np.array([210.,80.,145.])
POINTS=(.005,.04,.075)
RANGE=np.arange(20,301)/4000
ROT=np.exp(2j*np.pi/3)
BASE=E*np.array([1.,ROT**2,ROT])
PH="ABC"


def loads(kind="anti"):
    """Shape [hidden, branch, phase]."""
    if kind not in ("anti","flat","same","independent"):
        raise ValueError(kind)
    pairs=product(range(3),repeat=2) if kind=="independent" else [(h,h) for h in range(3)]
    remote={"anti":[2300,25300,25300],"flat":[52900/3]*3,
            "same":[25300,13800,13800],"independent":[2300,25300,25300]}[kind]
    return np.array([[np.roll([11500,2300,2300],h),np.roll(remote,j)] for h,j in pairs],float)


def flow(p,r,rs=RS,pf=1.):
    z=1+1j*K
    load=p*(1+1j*np.tan(np.arccos(pf)))
    branch=np.broadcast_to(BASE,p.shape)
    for _ in range(60):
        i=np.conj(load/branch)
        f=BASE-rs*z*i.sum(-2)
        v=np.stack([f-r*z*i[...,0,:],f-RN*z*i[...,1,:]],axis=-2)
        if np.max(np.abs(v-branch))<1e-10:
            break
        branch=v
    else:
        raise ArithmeticError("No convergence")
    if not np.isfinite(v).all() or np.max(abs(load-v*np.conj(i)))>1e-6:
        raise ArithmeticError("Terminal power mismatch")
    return np.concatenate((f[...,None,:],v),axis=-2),np.concatenate((i.sum(-2,keepdims=True),i),axis=-2)


def safe(v,i,vuf=False):
    mag=abs(v)/E
    allowed=((mag>=.95)&(mag<=1.05)&(abs(i)<=LIMITS[:,None])).all((-2,-1))
    if vuf:
        a,b,c=np.moveaxis(v,-1,0)
        ratio=np.abs((a+ROT**2*b+ROT*c)/(a+ROT*b+ROT**2*c))
        allowed &= (ratio<=.02).all(-1)
    return allowed


def apply(p,w):
    extra=np.eye(3)[:,None,:]*np.array([1.,0.])[:,None]
    return p[:,None]+extra*np.asarray(w)[...,None,None]


def continuous(p,r,rs=RS,pf=1.):
    """High-voltage, nonnegative PQ loading. Monotone current and sag constraints."""
    lower=np.zeros((len(p),3))
    upper=lower+18000.
    if not safe(*flow(p,r,rs,pf)).all() or safe(*flow(apply(p,upper),r,rs,pf)).any():
        raise ArithmeticError("Invalid brackets")
    for _ in range(32):
        mid=(lower+upper)/2
        ok=safe(*flow(apply(p,mid),r,rs,pf))
        lower,upper=np.where(ok,mid,lower),np.where(ok,upper,mid)
    return lower


def discrete(p,r,rs=RS,pf=1.,vuf=False):
    """Conservative 25 W grid, never count safe points beyond a failure."""
    grid=np.arange(0,18001,25.)
    v,i=flow(apply(p,grid[:,None,None]),r,rs,pf)
    ok=safe(v,i,vuf)
    if not ok[0].all() or ok[-1].any():
        raise ArithmeticError("Invalid initial state or bracket")
    return (np.cumprod(ok,axis=0).sum(0)-1)*25.,int((np.diff(ok.astype(int),axis=0)>0).sum())


def gap(r):
    u=abs(flow(loads(),r)[0])/E
    return float(u[0,1,0]-u[0,1,1])


def crossing(level):
    a,b=POINTS[0],POINTS[-1]
    if not gap(a)>level>gap(b):
        raise ValueError("No bracket")
    for _ in range(50):
        m=(a+b)/2
        if gap(m)>level:
            a=m
        else:
            b=m
    return (a+b)/2
