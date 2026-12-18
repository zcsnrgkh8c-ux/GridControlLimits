"""A posteriori projection of the AC uncertainty tube and attainable witnesses.
Refine only the 5 percent comparison. No change to the commissioned sensor.
"""
import numpy as np
from .config import model,Tube,OUT,networks,STYLES,RHO,E
from .tube import choose

R=RHO.index(.05)


def dual(f,mid_i,mid_v,scale,row,depth=5):
    """For Re(row @ delta_i), sum a finite adjoint expansion and keep its tail."""
    fac=mid_i/np.conj(mid_v)
    total=np.zeros_like(row)
    for _ in range(depth):
        total+=row
        row=np.conj(row*fac)@f.c.za
    return np.real(total*np.conj(scale/mid_v)),abs(total),abs(row)


def project(f,x,y,scale,idx,terminal,category,ri,dv):
    """Upper bound on radial projection error and absolute orthogonal component."""
    root=category=="thermal"
    a=x.sample(idx)
    b=y.sample(idx)
    va=a.v[:,f.cols]
    vb=b.v[:,f.cols]
    v=(va+vb)*.5
    i=(a.i+b.i)*.5
    if root:
        ca=f.root(a.i)[np.arange(len(idx)),terminal]
        cb=f.root(b.i)[np.arange(len(idx)),terminal]
        matrix=(np.arange(v.shape[1])%3==terminal[:,None]).astype(complex)
    else:
        ca=a.v[np.arange(len(idx)),terminal]
        cb=b.v[np.arange(len(idx)),terminal]
        matrix=-f.c.zh[terminal]
    direction=(ca+cb)/np.maximum(abs(ca+cb),1.e-16)
    coeff,w,tail=dual(f,i,v,scale[idx],np.conj(direction[:,None])*matrix)
    dr=ri[idx]
    uv=dv[idx][:,f.cols]
    base=(np.maximum(a.residual,b.residual)+.25*abs((va-vb)*(a.i-b.i))+1.e-8)
    residual=(base+dr*uv+.5*abs(va-vb)*dr+.5*abs(a.i-b.i)*uv)/abs(v)
    spread=(abs(coeff)+w*residual+tail*dr).sum(1)+1.e-7
    pa,pb=np.conj(direction)*ca,np.conj(direction)*cb
    return np.minimum(pa.real,pb.real)-spread,np.maximum(abs(pa.real),abs(pb.real))+spread,np.maximum(abs(pa.imag),abs(pb.imag))


def certified(f,x,y,scale):
    safe,_,dv,di,ri=f.enclose(x,y,abs(scale),detail=True)
    # Center failure already rules out safety. Inspect only possibly binding rows.
    live=(f.slack(x).min(1)>0)&(f.slack(y).min(1)>0)&~safe
    if not live.any():
        return safe
    rootmax=np.maximum(abs(f.root(x.i)),abs(f.root(y.i)))
    from .tube import floor_abs
    checks=[("low",floor_abs(x.v,y.v)-dv<=.9*E),
            ("high",np.maximum(abs(x.v),abs(y.v))+dv>=1.1*E),
            ("thermal",rootmax+di>=f.rating)]
    for category,needs in checks:
        idx,t=np.where(needs&live[:,None])
        if not len(idx):
            continue
        lo,hi,im=project(f,x,y,scale,idx,t,category,ri,dv)
        if category=="low":
            passed=lo>.9*E
        else:
            perp=im+(di if category=="thermal" else dv)[idx,t]
            passed=np.hypot(hi,perp)<(f.rating if category=="thermal" else 1.1*E)
        live[idx[~passed]]=False
    return safe|live


def radial_radii(f,p,scale):
    _,_,dv,_,ri=f.enclose(p,p,abs(scale),detail=True)
    result=dv.copy()
    for start in range(0,len(scale),8):
        idx,t=np.indices((min(8,len(scale)-start),dv.shape[1])).reshape(2,-1)
        idx+=start
        lo,hi,_=project(f,p,p,scale,idx,t,"v",ri,dv)
        center=abs(p.v[idx,t])
        tighter=np.maximum(center-lo,np.hypot(hi,dv[idx,t])-center)
        result[idx,t]=np.minimum(result[idx,t],tighter)
    return result.reshape(len(scale),-1,3)/E


def critical_sign(f,s,j,limit,scale):
    pt=f.injection(s,j,limit)
    kind=f.slack(pt).argmin(1)
    row=np.empty_like(s)
    for k in (0,1,2):
        ids=np.flatnonzero(kind==k)
        if not len(ids):
            continue
        if k==2:
            y=f.root(pt.i)[ids]
            t=abs(y).argmax(1)
            w=(np.arange(s.shape[1])%3==t[:,None]).astype(complex)
        else:
            y=pt.v[ids]
            t=(abs(y).argmin(1) if k==0 else abs(y).argmax(1))
            w=-f.c.zh[t]
        z=y[np.arange(len(ids)),t]
        row[ids]=(1 if k else -1)*np.conj(z/abs(z))[:,None]*w
    coeff,_,_=dual(f,pt.i,pt.v[:,f.cols],scale,row,depth=8)
    return np.where(coeff>=0,1.,-1.)


def tighter(f,s,j,lo,hi,scale):
    # Base run already covered [0,lo]. Every increase needs a full segment check.
    lo=lo.copy()
    hi=hi.copy()
    pt=f.injection(s,j,lo)
    for _ in range(13):
        p=(lo+hi)*.5
        t=f.injection(s,j,p)
        good=certified(f,pt,t,scale)
        lo,hi=np.where(good,p,lo),np.where(good,hi,p)
        pt=choose(good,t,pt)
    return lo


def refine(f,raw):
    s=f.demand()
    scale=.05*s
    js=[f.index(int(raw["node"]),a) for a in range(2)]
    high=raw["hi"]
    lo=raw["low"][R]
    low=np.stack([tighter(f,s,j,lo[:,a],high[:,a],scale) for a,j in enumerate(js)],axis=1)
    radius=radial_radii(f,f.point(s),scale)
    signs=[]
    vals=[]
    volts=[]
    errs=[]
    for a,j in enumerate(js):
        sign=critical_sign(f,s,j,high[:,a],scale)
        p=s+sign*scale
        pt=f.point(p)
        err=f.enclose(pt,pt,np.zeros_like(p.real))[2]
        signs.append(sign.astype(np.int8))
        vals.append(np.stack([f.witness(p,k,high[:,b]) for b,k in enumerate(js)],axis=1))
        volts.append(abs(pt.v).reshape(len(s),-1,3)/E)
        errs.append(err.reshape(len(s),-1,3)/E)
    assert (low>=lo).all() and (radius<=raw["radius"][R]+1.e-10).all()
    assert (np.array(vals)>low).all() and (raw["witness"][R]>low).all()
    return dict(low=low,radius=radius,signs=np.array(signs),vals=np.array(vals),
                volts=np.array(volts),errs=np.array(errs))


if __name__=="__main__":
    for net in networks():
        f=Tube(model(net))
        for style in STYLES:
            name=net.label+"_"+style
            with np.load(OUT/(name+".npz")) as z:
                raw=dict(z)
            better=refine(f,raw)
            np.savez_compressed(OUT/(name+"_projection.npz"),**better)
            print(name,round(float((better["low"]-raw["low"][R]).max()),1),flush=True)
