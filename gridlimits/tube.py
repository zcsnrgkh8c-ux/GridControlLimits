"""Current interpolation and nonlinear AC tubes over whole power intervals (W, V, A)."""
from dataclasses import dataclass
import numpy as np
from .feeders import E

@dataclass
class Point:
    i: np.ndarray
    v: np.ndarray
    residual: np.ndarray

    def sample(self,index):
        return Point(self.i[index],self.v[index],self.residual[index])


def choose(test,x,y):
    return Point(*(np.where(test[:,None],getattr(x,k),getattr(y,k)) for k in ("i","v","residual")))


def floor_abs(x,y):
    d=y-x
    t=np.clip(-np.real(x*np.conj(d))/np.maximum(abs(d)**2,1.e-28),0.,1.)
    return abs(x+t*d)


class Tube:
    def __init__(self,c):
        self.c=c
        self.e=np.tile(c.emf,len(c.net.parent))
        self.cols=(3*c.active[:,None]+np.arange(3)).ravel()
        self.za=abs(c.za)
        self.zh=abs(c.zh)
        self.rating=c.net.rated
        self.max_q=0.

    def demand(self):
        p=self.c.net.powers
        return p[:,self.c.active,:].reshape(len(p),-1).copy()

    def index(self,node,a):
        return 3*list(self.c.active).index(node)+a

    def point(self,s):
        v=self.c.e
        for _ in range(90):
            i=np.conj(s/v)
            u=self.c.e-i@self.c.za.T
            if np.max(abs(u-v))<1.e-9:
                break
            v=u
        else:
            raise ArithmeticError("AC center did not converge")
        w=self.e-i@self.c.zh.T
        residual=abs(s-w[:,self.cols]*np.conj(i))
        if not np.isfinite(w).all() or residual.max()>1.e-4:
            raise ArithmeticError("Invalid solution residual")
        return Point(i,w,residual)

    def root(self,i):
        return i.reshape(len(i),-1,3).sum(1)

    def slack(self,pt):
        u=abs(pt.v)
        i=abs(self.root(pt.i))
        values=[u.min(1)/E-.9,1.1-u.max(1)/E,1-i.max(1)/self.rating]
        if self.c.limits is not None:
            values.append(1-(abs(self.c.currents(pt.i))/self.c.limits).max((1,2)))
        return np.stack(values,axis=1)

    def enclose(self,l,h,radius,*,detail=False,source_radius=0.):
        """Return all-state safety, all-state failure, radii and contraction check.

        When ``source_radius > 0``, certifies simultaneously across the continuous
        upstream source-voltage interval ``[alpha0 - source_radius, alpha0 + source_radius]``
        by adding ``de = source_radius * E`` into the Banach self-map and voltage envelope.
        """
        m=floor_abs(l.v,h.v)
        M=np.maximum(abs(l.v),abs(h.v))
        b=np.maximum(abs(l.i),abs(h.i))
        d=(radius+np.maximum(l.residual,h.residual)
           +.25*abs((l.v[:,self.cols]-h.v[:,self.cols])*(l.i-h.i))+1.e-8)
        v=m[:,self.cols]
        if source_radius:
            de=float(source_radius)*E
            u=np.full_like(v,de)
            for _ in range(10):
                prev=u
                u=de+((d+b*u)/np.maximum(1.,v-u))@self.za.T
            u+=np.max(abs(u-prev),axis=1,keepdims=True)*2+1.e-8
            den=np.maximum(v-u,1.)
            r=(d+b*u)/den
            q=(((b+r)/den)@self.za.T).max(1)
            ok=((v-u>1).all(1)&(de+r@self.za.T<=u).all(1)&(q<1))
            if not ok.all():
                raise ArithmeticError("No contraction certificate, split or withhold")
            self.max_q=max(self.max_q,float(q.max()))
            dv=de+r@self.zh.T+1.e-8
        else:
            u=np.zeros_like(v)
            # Iterate for efficiency only. The verified self-map and contraction
            # inequalities below, rather than the iteration count, are the certificate.
            for _ in range(7):
                prev=u
                u=((d+b*u)/np.maximum(1.,v-u))@self.za.T
            u+=np.max(abs(u-prev),axis=1,keepdims=True)*2+1.e-8
            den=np.maximum(v-u,1.)
            r=(d+b*u)/den
            q=(((b+r)/den)@self.za.T).max(1)
            ok=((v-u>1).all(1)&(r@self.za.T<=u).all(1)&(q<1))
            if not ok.all():
                raise ArithmeticError("No contraction certificate, split or withhold")
            self.max_q=max(self.max_q,float(q.max()))
            dv=r@self.zh.T+1.e-8
        di=self.root(r)+1.e-8
        if (m-dv<=.8*E).any():
            raise ArithmeticError("Cannot identify high branch")
        jl,jh=self.root(l.i),self.root(h.i)
        big=np.maximum(abs(jl),abs(jh))
        small=floor_abs(jl,jh)
        safe=((m-dv>.9*E).all(1)&(M+dv<1.1*E).all(1)&(big+di<self.rating).all(1))
        bad=((M+dv<.9*E).any(1)|(m-dv>1.1*E).any(1)|(small-di>self.rating).any(1))
        if self.c.limits is not None:
            il,ih=self.c.currents(l.i),self.c.currents(h.i)
            uncertainty=self.c.currents(r,radii=True)+1.e-8
            safe &= (np.maximum(abs(il),abs(ih))+uncertainty<self.c.limits).all((1,2))
            bad |= (floor_abs(il,ih)-uncertainty>self.c.limits).any((1,2))
        if detail:
            return safe,bad,dv,di,r
        return safe,bad,dv,di

    def injection(self,s,j,p):
        load=s.copy()
        load[:,j]+=p
        return self.point(load)

    def nominal_upper(self,s,j):
        """Actual unsafe witness at the right endpoint. No monotonicity inference."""
        z=abs(self.c.za[j,j])
        trial=min(.36*self.c.net.kva*1000,4000/max(z,.00001))
        hi=np.zeros(len(s))
        lo=np.zeros(len(s))
        search=np.ones(len(s),bool)
        for _ in range(35):
            if not search.any():
                break
            hi[search]=trial
            good=self.slack(self.injection(s[search],j,trial)).min(1)>0
            search[search.copy()]=good
            lo[search]=trial
            trial*=1.24
        if search.any():
            raise ArithmeticError("Could not bound nominal center")
        for _ in range(21):
            mid=(hi+lo)/2
            good=self.slack(self.injection(s,j,mid)).min(1)>0
            lo,hi=np.where(good,mid,lo),np.where(good,hi,mid)
        hi=hi+.05
        p=self.injection(s,j,hi)
        if not self.enclose(p,p,np.zeros_like(s.real))[1].all():
            raise ArithmeticError("Right endpoint not an unsafe witness")
        return hi

    def path(self,s,j,upper,d):
        """Eight initial intervals, then refine the first uncertified piece.
        Continue certifying existence all the way to upper, including after a failure.
        Adjacent sections use exactly the same approximate current at the joint.
        """
        p0=self.point(s)
        if not self.enclose(p0,p0,d)[0].all():
            raise ArithmeticError("Initial load set not certified")
        low=np.zeros(len(s))
        high=upper.copy()
        left=p0
        live=np.ones(len(s),bool)
        prev=p0
        for t in range(1,9):
            power=upper*t/8
            pt=self.injection(s,j,power)
            safe=self.enclose(prev,pt,d)[0]
            stop=live&~safe
            high[stop]=power[stop]
            live=live&safe
            left=choose(live,pt,left)
            low[live]=power[live]
            prev=pt
        if live.any():
            raise ArithmeticError("Certified safe through known failure")
        for _ in range(16):
            mid=.5*(low+high)
            pt=self.injection(s,j,mid)
            safe=self.enclose(left,pt,d)[0]
            # An uncertified long segment does not exclude a shorter safe one.
            # Only accepted intervals contribute to the reported lower bound.
            low,high=np.where(safe,mid,low),np.where(safe,high,mid)
            left=choose(safe,pt,left)
        return low

    def witness(self,s,j,upper):
        """Pointwise failure witnesses. Infinite result gives no extra bound."""
        lo=np.zeros(len(s))
        hi=upper.copy()
        pt=self.injection(s,j,hi)
        valid=self.slack(pt).min(1)<-1.e-7
        for _ in range(12):
            p=(lo+hi)/2
            good=self.slack(self.injection(s,j,p)).min(1)>-2.e-7
            lo,hi=np.where(good,p,lo),np.where(good,hi,p)
        pt=self.injection(s,j,hi)
        fail=self.enclose(pt,pt,np.zeros_like(s.real))[1]
        return np.where(valid&fail,hi,np.inf)
