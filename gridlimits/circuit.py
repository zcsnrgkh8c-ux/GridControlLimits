"""Multiphase radial impedance matrix and high-voltage iteration."""
import numpy as np
from .feeders import E, EMF

class Circuit:
    """Four-wire series tree with ideal switches, fixed primary and winding leakage."""
    def __init__(self,net,*,primitive=None,source_pu=1.,limits=None):
        self.net=net
        n=len(net.parent)
        if not np.isfinite(source_pu) or source_pu<=0:
            raise ValueError("source_pu")
        self.source_pu=float(source_pu)
        self.emf=EMF*self.source_pu
        self.limits=None if limits is None else np.asarray(limits,float)
        if self.limits is not None and (self.limits.shape!=(n,4) or not (self.limits>0).all()):
            raise ValueError("expected positive line limits (including neutral)")
        a=np.eye(n)
        for j in range(1,n):
            a[j]+=a[net.parent[j]]
        self.paths=a
        self.src_z=(.001+.04j)*400**2/(net.kva*1000)
        self.primitive=np.eye(4)*net.z[:,:,None] if primitive is None else np.asarray(primitive,complex)
        if (self.primitive.shape!=(n,4,4) or not np.isfinite(self.primitive).all() or
                not np.allclose(self.primitive,self.primitive.swapaxes(1,2))):
            raise ValueError("four-conductor symmetric series matrices required")
        # Single grounded source, no shunts: iN=-sum(iABC), uAN=uA-uN.
        transform=np.vstack([np.eye(3),-np.ones(3)])
        self.blocks=transform.T@self.primitive@transform
        self.blocks[0]=np.eye(3)*self.src_z
        self.active=np.flatnonzero(net.has_load)
        self.a=np.ascontiguousarray(a[self.active].T)
        self.zh=np.einsum('je,eab,ek->jakb',a,self.blocks,self.a,optimize=True).reshape(3*n,-1)
        self.za=np.ascontiguousarray(self.zh.reshape(n,3,-1)[self.active].reshape(len(self.active)*3,-1))
        self.e=np.tile(self.emf,len(self.active))

    def currents(self,i,*,radii=False):
        abc=(i.reshape(len(i),-1,3).transpose(0,2,1)@self.a.T).transpose(0,2,1)
        neutral=abc.sum(2,keepdims=True)
        return np.concatenate((abc,neutral if radii else -neutral),axis=2)

    def solve(self,p):
        flat=p[:,self.active,:].reshape(len(p),-1)
        v=self.e
        for _ in range(150):
            j=np.conj(flat/v)
            u=self.e-j@self.za.T
            if np.max(abs(u-v))<1.e-8:
                break
            v=u
        else:
            raise ArithmeticError("Power flow not converged")
        terms=np.tile(self.emf,len(self.net.parent))-j@self.zh.T
        amps=(j.reshape(len(p),-1,3).transpose(0,2,1)@self.a.T).transpose(0,2,1)
        volts=terms.reshape(len(p),-1,3)
        if not np.isfinite(terms).all() or np.max(abs(volts[:,self.active]*np.conj(j.reshape(len(p),-1,3))-p[:,self.active]))>1.e-4:
            raise ArithmeticError("Power mismatch")
        return abs(volts)/E,abs(amps)

    def reserve(self,p):
        if self.limits is not None:
            from .tube import Tube
            f=Tube(self)
            y=f.slack(f.point(p[:,self.active,:].reshape(len(p),-1)))
            y[:,:2]*=10
            return y
        v,i=self.solve(p)
        return np.stack([(v.min((1,2))-.90)/.10,(1.10-v.max((1,2)))/.10,
                         1-i[:,0,:].max(1)/self.net.rated],axis=1)
