"""Tree path impedance and high-voltage fixed-point enclosures. Volt, ampere, watt."""
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parents[2]/"outputs"/"information-20261218-radial"
E=230.
ERR=.002
PHASES="ABC"
ROT=np.exp(2j*np.pi/3)
SOURCE=E*np.array([1,ROT**2,ROT])
BASE=(2,4,8,12,14,6,9,32,30)  # milliohm, indexed by receiving bus
PAIRS=list(product(range(3),repeat=2))


@dataclass(frozen=True)
class Tree:
    name: str
    parent: tuple
    r: tuple=BASE
    mutual: float=0.

    def with_trunk(self,r_mohm):
        return replace(self,r=(self.r[0],r_mohm,*self.r[2:]))


TREES=[
    Tree("star",(-1,0,1,1,1,1,1,1,1)),
    Tree("laterals",(-1,0,1,2,5,1,5,3,4)),
    Tree("balanced",(-1,0,1,1,2,2,3,4,3)),
    Tree("shared",(-1,0,1,2,3,4,4,5,6)),
    Tree("broom",(-1,0,3,4,1,3,3,3,3)),
    Tree("inline",(-1,0,1,2,1,8,8,8,1)),
    Tree("chain",(-1,0,1,2,3,4,5,8,6),(2,4,3,4,3,4,3,22,10)),
    Tree("compact",(-1,0,1,1,1,1,1,1,1),tuple(x*.12 for x in BASE)),
]
CASES=TREES+[replace(t,name=t.name+"_coupled",mutual=.08) for t in TREES]


def paths(parent):
    # A[e,i] = 1 iff edge e lies on root-to-i path; e=0 includes source.
    if not parent or parent[0]!=-1:
        raise ValueError("Missing root")
    a=np.zeros((len(parent),len(parent)))
    for i in range(len(parent)):
        j=i
        while True:
            if not 0<=j<len(parent) or a[j,i]:
                raise ValueError("Not a tree")
            a[j,i]=1.
            if j==0:
                break
            j=parent[j]
    return a


def impedance(a,blocks):
    """Blocks may be different complex phase impedance matrices on each edge."""
    if blocks.shape!=(len(a),3,3):
        raise ValueError("Missing line impedance")
    return np.einsum('ei,eab,ej->iajb',a,blocks,a,optimize=True).reshape(3*len(a),-1)


def demand(kw=0.):
    s=np.zeros((9,9,3))
    delta=np.zeros_like(s)
    s[:,1:7]=50
    delta[:,1:7]=15
    for h,(l,n) in enumerate(PAIRS):
        s[h,7]=np.roll([11500.,2300,2300],l)
        s[h,8]=np.roll([16100.,1150,1150],n)
    delta[:,7:]=150
    if kw:
        s=np.repeat(s[:,None],3,axis=1)
        s[:,:,7]+=1000*kw*np.eye(3)
        delta=np.broadcast_to(delta[:,None],s.shape)
    return s,delta


class Feeder:
    def __init__(self,t):
        self.tree=t
        self.a=paths(t.parent)
        self.n=len(self.a)
        if len(t.r)!=self.n or min(t.r)<=0:
            raise ValueError("Check edge resistances")
        self.lines=np.asarray(t.r)[:,None,None]*.001*(1+.4j)*(np.eye(3)+t.mutual*np.ones((3,3)))
        self.z=impedance(self.a,self.lines)
        self.e=np.tile(SOURCE,self.n)
        self.route=np.kron(self.a,np.eye(3))
        self.limit=np.full((self.n,3),180.)
        self.limit[0]=210.
        if self.n>1:
            self.limit[1]=130.
        if self.n>7:
            self.limit[7]=80.

    def solve(self,s):
        s=np.asarray(s)
        if s.shape[-2:]!=(self.n,3):
            raise ValueError("Expected bus x phase")
        flat=s.reshape(-1,3*self.n)
        v=np.broadcast_to(self.e,flat.shape)
        for _ in range(100):
            u=self.e-np.conj(flat/v)@self.z.T
            if np.max(abs(u-v))<1.e-11:
                break
            v=u
        else:
            raise ArithmeticError("AC iteration did not converge")
        load=np.conj(flat/u)
        residual=abs(u-self.e+load@self.z.T)
        if not np.isfinite(residual).all() or np.max(residual)>1e-8:
            raise ValueError("Invalid AC residual")
        return tuple(x.reshape(s.shape) for x in (u,load@self.route.T,residual))

    def enclose(self,s,delta):
        """A posteriori componentwise voltage and line-current bounds around each center."""
        if np.any(delta<0) or delta.shape!=s.shape:
            raise ValueError("Invalid uncertainty radii")
        v,i,res=self.solve(s)
        d=delta.reshape(-1,3*self.n)
        peak=abs(s.reshape(d.shape))+d
        az=abs(self.z)
        beta=(peak@az.T).max(1)/E**2
        if np.any(beta>=.25):
            raise ValueError("No contraction certificate; do not label as unsafe")
        lower=E*(1+np.sqrt(1-4*beta[:,None]))/2
        if np.any(abs(v.reshape(d.shape)-self.e)>E-lower+1.e-8):
            raise ValueError("Wrong solution branch")
        ratio=peak/lower**2
        q=(ratio@az.T).max(1,keepdims=True)
        base=(d/lower)@az.T+res.reshape(d.shape)+1.e-10
        dv=np.zeros_like(base)
        for _ in range(12):
            dv=base+(dv*ratio)@az.T
        tail=np.max(abs(base+(dv*ratio)@az.T-dv),axis=1,keepdims=True)
        dv+=(tail+1.e-10)/(1-q)
        if np.any(dv<base+(dv*ratio)@az.T):
            raise ArithmeticError("Radius failed supersolution check")
        di=(d/lower+ratio*dv)@self.route.T+1.e-9
        return v,i,dv.reshape(s.shape),di.reshape(s.shape),float(beta.max())

    def safe(self,v,i,dv=0.,di=0.):
        return ((abs(v)-dv>.95*E)&(abs(v)+dv<1.05*E)&
                (abs(i)+di<self.limit)).all((-2,-1))

    def model(self,kw=12.,uncertainty=1.):
        """Nine-bus experiment. For arbitrary trees call evaluate with custom scenarios."""
        if kw<=0:
            raise ValueError("The experiment requires positive added power")
        s,d=demand()
        post,rad=demand(kw)
        return self.evaluate(s,d*uncertainty,post,rad*uncertainty)

    def evaluate(self,s,d,post,rad):
        """Arrays [mode,(action),bus,phase]. Post boxes must cover the action images."""
        if s.ndim!=3 or post.ndim!=4 or len(post)!=len(s) or not post.shape[1]:
            raise ValueError("Invalid state or action axes")
        v,i,dv,di,b0=self.enclose(s,d)
        if not self.safe(v,i,dv,di).all():
            raise ArithmeticError("Initial box not certified for "+self.tree.name)
        w,j,dw,dj,b1=self.enclose(post,rad)
        actual=self.safe(w,j)
        guaranteed=self.safe(w,j,dw,dj)
        fails=((abs(w)+dw<=.95*E)|(abs(w)-dw>=1.05*E)|
               (abs(j)-dj>=self.limit)).any((-2,-1))
        if np.any(actual & fails) or np.any(guaranteed & ~actual):
            raise ArithmeticError("Inconsistent labels")
        first=self.e-np.conj(s.reshape(len(s),-1)/self.e)@self.z.T
        linear=1+np.real((first-self.e)/self.e)
        return dict(center=abs(v).reshape(len(s),-1)/E,radius=dv.reshape(len(s),-1)/E,
                    actual=actual,guaranteed=guaranteed,fails=fails,linear=linear,
                    current=abs(i).reshape(len(s),-1),current_radius=di.reshape(len(s),-1),
                    beta=max(b0,b1))
