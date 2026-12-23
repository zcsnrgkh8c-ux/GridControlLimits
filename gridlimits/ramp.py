"""Verified delivery ladders. A failed sufficient test never labels an outage."""
import numpy as np


def ladder(f,s,node,power,steps=10,rho=0.,strict=False,source_radius=0.):
    if not (0<=rho<1 and steps>=1 and power>0 and source_radius>=0.):
        raise ValueError("ramp parameters")
    pt=f.point(s)
    d=abs(s)*rho
    pre=f.enclose(pt,pt,d,source_radius=source_radius)[0]
    levels=np.zeros((len(s),2),int)
    for a in (0,1):
        j=f.index(node,a)
        live=np.flatnonzero(pre)
        left=pt.sample(live)
        def certify(ids,x,y,l,depth):
            if not len(ids):
                return np.empty(0,bool)
            try:
                right=f.injection(s[ids],j,y)
                safe=f.enclose(l,right,d[ids],source_radius=source_radius)[0]
            except ArithmeticError:
                if not depth:
                    if strict:
                        raise
                    return np.zeros(len(ids),bool)
                safe=np.zeros(len(ids),bool)
                right=None
            if safe.all():
                return safe
            unsure=~safe
            if right is not None:
                bad=f.enclose(right,right,d[ids],source_radius=source_radius)[1]
                unsure &= ~bad
                if not strict:
                    # Subdivision tightens interpolation, not the load uncertainty.
                    unsure &= f.enclose(right,right,d[ids],source_radius=source_radius)[0]
            if unsure.any():
                if not depth:
                    if strict:
                        raise ArithmeticError("unresolved segment")
                    return safe
                mid=(x+y)/2
                pos=np.flatnonzero(unsure)
                ok=certify(ids[pos],x,mid,l.sample(pos),depth-1)
                pos=pos[ok]
                if len(pos):
                    m=f.injection(s[ids[pos]],j,mid)
                    safe[pos]=certify(ids[pos],mid,y,m,depth-1)
            return safe
        for k in range(1,steps+1):
            if not len(live):
                break
            y=power*k/steps
            keep=certify(live,power*(k-1)/steps,y,left,12 if strict else 4)
            live=live[keep]
            levels[live,a]=k
            if len(live) and k<steps:
                left=f.injection(s[live],j,y)
    return pre,levels
