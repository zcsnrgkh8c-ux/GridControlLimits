"""Continuous enclosure of real-power ramp, node uncertainty and series R errors."""
from dataclasses import replace
from itertools import product
import numpy as np
from evals.robust_information.tube import floor_abs
from .config import E,Tube,model,RHO,KAPPA,EPS

# A missing lower proof never supplies an upper (failure) witness.
class Family:
    def __init__(self,net,plan,slice_,pieces=8):
        self.f=f=Tube(model(net))
        self.s=s=f.demand()[slice_]
        self.plan=plan
        self.n=len(s)
        self.z=abs(f.c.zh)
        self.r=np.maximum(f.c.zh.real-f.c.src_z.real*np.tile(np.eye(3),
                         (len(net.buses),len(f.c.active))),0.)
        self.j=[f.index(plan["node"],a) for a in (0,1)]
        self.qmax=0.
        self.qbranch=0.
        a0=f.point(s)
        self.y=abs(a0.v).reshape(self.n,-1,3)/E
        blocks=[(a0,a0)]
        for a in self.j:
            peak=abs(s)*(1+RHO+.04)
            peak[:,a]+=plan["power"]
            self.qbranch=max(self.qbranch,float((peak@(self.z+KAPPA*self.r)[f.cols].T).max()/(.8*E)**2))
            p=a0
            for k in range(1,pieces+1):
                q=f.injection(s,a,k*plan["power"]/pieces)
                blocks.append((p,q))
                p=q
        if self.qbranch>=1:
            raise ArithmeticError("Branch uniqueness requires subdivision or a stronger proof")
        self.pieces=pieces
        def stack(k,side):
            return np.vstack([getattr(x[side],k) for x in blocks])
        l,h=stack("v",0),stack("v",1)
        i,j=stack("i",0),stack("i",1)
        self.minv=floor_abs(l,h)
        self.maxv=np.maximum(abs(l),abs(h))
        self.maxi=np.maximum(abs(f.root(i)),abs(f.root(j)))
        self.b=np.maximum(abs(i),abs(j))
        self.res=(np.maximum(stack("residual",0),stack("residual",1))
                  +.25*abs((h[:,f.cols]-l[:,f.cols])*(j-i))+1.e-8)
        self.load=np.tile(abs(s),(len(blocks),1))

    def radii(self,rho,dr,detail=False):
        cols=self.f.cols
        m=self.minv[:,cols]
        d=self.res+rho*self.load
        z=self.z+dr*self.r
        shift=self.b@(dr*self.r).T
        u=shift[:,cols]
        for _ in range(10):
            prev=u
            u=(d+self.b*u)/np.maximum(m-u,1.)@z[cols].T+shift[:,cols]
        u+=np.max(abs(u-prev),axis=1,keepdims=True)*3+1.e-8
        if (m-u<1).any():
            raise ArithmeticError("Unverified tube")
        r=(d+self.b*u)/(m-u)
        dv=r@z.T+shift
        q=(((self.b+r)/(m-u))@z[cols].T).max()
        self.qmax=max(self.qmax,float(q))
        if q>=1 or (dv[:,cols]>u+1.e-12).any() or (self.minv-dv<=.8*E).any():
            raise ArithmeticError("Continuous tube not proved")
        result=dv+1.e-8,self.f.root(r)+1.e-8
        if detail:
            return *result,r
        return result

    def evaluate(self,radii,eps):
        dv,di=radii
        ok=((self.minv-dv>.90*E).all(1)&(self.maxv+dv<1.10*E).all(1)&
            (self.maxi+di<self.f.rating).all(1)).reshape(-1,self.n)
        active=ok[1:].reshape(2,self.pieces,self.n).all(1).T & ok[0,:,None]
        spread=dv[:self.n].reshape(self.n,-1,3)/E+eps
        return self.y,spread,active


def chord(first,last,u):
    # Convexity of the componentwise majorant gives an upper chord in the
    # drift parameter. Require ordered endpoint radii.
    if not 0<=u<=1:
        raise ValueError("Drift out of range")
    return tuple(lo+u*np.maximum(hi-lo,0) for lo,hi in zip(first,last))


def varied(net,dr):
    return replace(net,z=net.z+net.z.real*dr)


def witness(net,plan,sl,rho,dr,rich=False):
    """A row's label 1 means a proved violation, never just lack of certification."""
    f=Tube(model(varied(net,dr)))
    base=f.demand()[sl]
    signs=[[0,0,0],[1,1,1]]
    if rich:
        signs.extend(v for v in product((-1,1),repeat=3) if v!=(1,1,1))
    samples=np.vstack([base*np.tile(1+rho*np.array(sign),len(f.c.active)) for sign in signs])
    def state(s):
        p=f.point(s)
        ok,bad,dv,_=f.enclose(p,p,np.zeros_like(s.real))
        if not (ok|bad).all():
            raise ArithmeticError("Numerically unresolved witness")
        return abs(p.v).reshape(len(s),-1,3)/E,dv.reshape(len(s),-1,3)/E,bad
    y,dy,initial=state(samples)
    failed=[]
    for a in range(2):
        z=samples.copy()
        z[:,f.index(plan["node"],a)]+=plan["power"]
        failed.append(initial|state(z)[2])
    return y,dy,np.column_stack(failed),np.tile(np.arange(len(base)),len(signs)),initial
