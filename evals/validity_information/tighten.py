"""Additional independent certificate after initial wide intervals.
Center resistance halfway through its admissible interval; project radial changes.
"""
import numpy as np
from .config import EPS,KAPPA,RHO,E,networks,load,save,table,split
from .envelope import Family,varied
from .lifetime import events,repair,classify


def joint_support(fam,i,v,scale,w0,t,direction,dr,thermal):
    """Include the SAME R perturbation in the direct and current-feedback terms."""
    f=fam.f
    fac=i/np.conj(v)
    total=np.zeros_like(w0)
    tail=w0
    for _ in range(9):
        total+=tail
        tail=np.conj(tail*fac)@f.c.za
    coeff=np.real(total*np.conj(scale/v))
    def push(x):
        return (x.reshape(len(x),-1,3).transpose(0,2,1)@f.c.a.T).transpose(0,2,1)
    load=push(i)
    adj=push(np.conj(total*fac))
    if not thermal:
        adj-=direction[:,None,None]*f.c.paths[t//3,:,None]*np.eye(3)[t%3,None,:]
    resistance=dr*f.c.net.z.real
    phases=(abs((adj*load).real)*resistance[None,:,:3]).sum((1,2))
    neutral=(abs((adj.sum(2)*load.sum(2)).real)*resistance[None,:,3]).sum(1)
    return abs(coeff).sum(1)+phases+neutral,abs(total),abs(tail)


def directional(fam,rho=RHO,kappa=KAPPA,eps=EPS):
    dr=(kappa/2)/(1+kappa/2)
    f=fam.f
    dv,di,ri=fam.radii(rho,dr,True)
    p0=f.point(fam.s)
    n=fam.n
    pre=abs(p0.v).reshape(n,-1,3)/E
    rpre=dv[:n].reshape(n,-1,3)/E+eps
    live=np.ones(len(dv),bool)
    constraints=[("low",fam.minv-dv<=.9*E),("high",fam.maxv+dv>=1.1*E),
                 ("current",fam.maxi+di>=f.rating)]
    blocks=[(p0,p0)]
    for j in fam.j:
        left=p0
        for k in range(1,fam.pieces+1):
            right=f.injection(fam.s,j,fam.plan["power"]*k/fam.pieces)
            blocks.append((left,right))
            left=right
    def mat(side,attr):
        return np.vstack([getattr(bl[side],attr) for bl in blocks])
    il,ir=mat(0,"i"),mat(1,"i")
    vl,vr=mat(0,"v"),mat(1,"v")
    for category,mask in constraints:
        idx,terminal=np.where(mask&live[:,None])
        for k in range(0,len(idx),256):
            row=idx[k:k+256]
            t=terminal[k:k+256]
            i=(il[row]+ir[row])*.5
            delta_i=abs(il[row]-ir[row])*.5
            v=(vl[row][:,f.cols]+vr[row][:,f.cols])*.5
            delta_v=abs(vl[row][:,f.cols]-vr[row][:,f.cols])*.5
            if category=="current":
                a=f.root(il)[row,t]
                b=f.root(ir)[row,t]
                H=(np.arange(i.shape[1])%3==t[:,None]).astype(complex)
                perp=di[row,t]
            else:
                a=vl[row,t]
                b=vr[row,t]
                H=-f.c.zh[t]
                perp=dv[row,t]
            direction=np.conj(a+b)/np.maximum(abs(a+b),1.e-12)
            support,w,tail=joint_support(fam,i,v,rho*fam.s[row%n],direction[:,None]*H,
                                         t,direction,dr,category=="current")
            extra=((delta_i+ri[row])@(dr*fam.r[f.cols]).T)
            remainder=(fam.res[row]+ri[row]*dv[row][:,f.cols]+delta_v*ri[row]+
                       delta_i*dv[row][:,f.cols]+abs(i)*extra)/abs(v)
            spread=support+(w*remainder+tail*ri[row]).sum(1)+1.e-7
            if category!="current":
                # Delta Z is real. Project the direct drop before taking absolute values.
                spread+=(dr*fam.r[t]*(delta_i+ri[row])).sum(1)
            aa,bb=direction*a,direction*b
            lo=np.minimum(aa.real,bb.real)-spread
            hi=np.maximum(abs(aa.real),abs(bb.real))+spread
            orth=np.maximum(abs(aa.imag),abs(bb.imag))+perp
            ok=(lo>.9*E if category=="low" else
                np.hypot(hi,orth)<(f.rating if category=="current" else 1.1*E))
            live[row[~ok]]=False
    ok=live.reshape(-1,n)
    return pre,rpre,ok[1:].reshape(2,fam.pieces,n).all(1).T&ok[0,:,None]


def refine(net,p,sl,rec):
    g=Family(net,p,sl)
    y,r,s=g.evaluate(g.radii(RHO,KAPPA),EPS)
    h=Family(varied(net,KAPPA/2),p,sl,pieces=32 if rec["status"]=="unresolved" else 8)
    a,b,ok=directional(h)
    # Intersect two enclosures of the same reachable observations.
    left=np.maximum(y-r,a-b)
    right=np.minimum(y+r,a+b)
    if (right<left).any():
        raise AssertionError("Empty observed set")
    y=(right+left)/2
    r=(right-left)/2+1.e-14
    safe=s|ok
    n=g.n
    lo=events(y,r,~safe,p,np.arange(1,n+1),n+1)
    keys=("rule","sensor","physical")
    lo=np.maximum(lo,[rec[k+"_lo"] for k in keys])
    hi=np.array([rec[k+"_hi"] for k in keys])
    if (lo>hi).any():
        raise AssertionError("Contradictory bounds")
    where=repair(y,r,safe,p)
    status=classify(lo,hi,where,n)
    if rec["status"]!="unresolved" and status!=rec["status"]:
        raise AssertionError("Lost an earlier certificate")
    other=None
    if status=="add":
        for j in range(len(net.parent)):
            if repair(y,r,safe,dict(site=j))==[j]:
                other=net.buses[j]
                break
    return dict(rec,status=status,original=rec["status"],alternate=other,
                config=[] if where is None else [net.buses[j] for j in where],
                **{k+"_lo":int(lo[q]) for q,k in enumerate(keys)}),y,r,safe


def main():
    from collections import Counter
    base=load("audit")
    rows=[]
    plans=load("plans")
    for net in networks():
        for p in [d for d in plans if d["name"]==net.label]:
            for a,b in split(net.label)[1]:
                rec=base[len(rows)]
                assert (rec["net"],rec["style"],rec["first"])==(net.label,p["style"],a+1)
                item,*_=refine(net,p,slice(a,b),rec)
                rows.append(item)
        print(net.label,Counter(d["status"] for d in rows),flush=True)
    save("refined",rows)
    table("refined",rows)


if __name__=="__main__":
    main()
