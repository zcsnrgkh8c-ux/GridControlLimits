"""Small exact enumerations, continuous load-box certificates and cut experiments."""
import csv
import json
from itertools import combinations
import numpy as np
from .model import (Pairs, E, AMP_ERR, PU_ERR, ODD, OUT, SHAPES, SIZES, bits,
                    reference_limit, representatives, safe_labels, Tree, Feeder)


def gap_cost(k, gap):
    if k<1 or gap<1 or gap>k or (k-gap)%2:
        raise ValueError("Invalid margin promise")
    return k-gap+1


def exhaustive_projection(states, decisions):
    """Independent check by projection of all promised states on each subset of bits."""
    k=states.shape[1]
    for n in range(k+1):
        for obs in combinations(range(k),n):
            groups={}
            for x,y in zip(states,decisions,strict=True):
                a=tuple(x[list(obs)])
                if groups.setdefault(a,y)!=y:
                    break
            else:
                return list(obs)
    raise AssertionError("No observable solution")


def local(k,n,shape,eta,skew=0.):
    net=Pairs(k,n,shape,eta,skew)
    f=net.grid
    x=bits(k)
    base=net.loads(x)
    # Simultaneous upper bound, deliberately allowing both A and B to be heavy.
    peak=base[:1]+net.delta(base[:1])
    peak[:,net.u]=[15100.,15100.,1100.]
    peak[:,net.w]=[9100.,9100.,1100.]
    beta=float((abs(f.z)@peak.ravel()).max()/E**2)
    if not (beta<.05*.95 and peak.sum(1).max()/(.95*E)<1000.
            and 9100/(.95*E)<52<14900/(1.05*E)
            and 2100/(.95*E)+AMP_ERR<24<8900/(1.05*E)-AMP_ERR):
        raise AssertionError("Analytic certificate failed")
    paths,flip_error=(None,None) if skew else net.signature()
    v,i,_=f.solve(base)
    if not f.safe(v,i).all() or not np.array_equal(abs(i[:,net.u,0])>=24,x):
        raise AssertionError("Pre-state check failed")
    src=i[:,0]
    spread=float(abs(src-src[0]).max())
    if not skew and spread>1.e-8:
        raise AssertionError("Complex source current differs")
    for a,expected in ((x,True),(x ^ np.eye(k,dtype=int)[0],False)):
        w,j,_=f.solve(net.loads(x,a))
        if not np.all(f.safe(w,j)==expected):
            raise AssertionError("Unexpected action")
    # All configurations verified analytically. Also check direct numerical signature.
    return dict(k=k,n=n,shape=shape,eta=eta,skew=skew,beta=beta,states=len(x),
                source_span_A=spread,source_magnitude_half_A=float(np.ptp(abs(src),axis=0).max()/2),
                sites=None if skew else k,bits=None if skew else k,
                selected=net.u.tolist(),paths=paths,flip_error_A=flip_error)


def shared(k):
    net=Pairs(k)
    f=net.grid
    lim=reference_limit()
    f.limit[1]=lim
    x=representatives(k)
    paths,flip=net.signature()
    pre=net.loads(x)
    ok,_,(v,i,dv,di,beta)=safe_labels(net,pre)
    if not ok.all():
        raise AssertionError("Unsafe pre-state")
    # Exact at nominal loads. For a continuous box use one valid outer gap and one
    # attainable conflicting pair. All placements are single-branch or single-bus.
    y=abs(i[:,2:,0])
    u=abs(v[:,2:,0])/E
    heavy=pre[:,2:,0]>5000./k
    amp_half=float((y[heavy].min()-y[~heavy].max())/2)
    volt_half=float((u[~heavy].min()-u[heavy].max())/2)
    ir=di[:,2:,0]
    vr=dv[:,2:,0]/E
    amp_min=float(((y-ir)[heavy].min()-(y+ir)[~heavy].max())/2)
    volt_min=float(((u-vr)[~heavy].min()-(u+vr)[heavy].max())/2)
    if (amp_min>AMP_ERR)!=(amp_half>AMP_ERR) or volt_min<=PU_ERR:
        raise AssertionError("Unresolved measurement interval")
    # The two adjacent command classes only differ in one pair. Ensure every
    # magnitude channel is compatible when the scalar A-channel is insufficient.
    mid=k//2
    clash=float(abs(abs(i[mid+1])-abs(i[mid])).max()/2)
    if abs(amp_half-clash)>1.e-8:
        raise AssertionError("Unmodelled information on another coordinate")
    margins=[]
    for a in (0,1):
        z=net.loads(x,a)
        passed,failed,(w,j,dw,dj,b)=safe_labels(net,z)
        chosen=(2*x.sum(1)>k).astype(int)==a
        if not np.array_equal(passed,chosen) or not np.array_equal(failed,~chosen):
            raise AssertionError("Wrong robust labels")
        if (abs(w)-dw).min()<=.95*E or (abs(w)+dw).max()>=1.05*E:
            raise AssertionError("Voltage confounder")
        other=f.limit.copy()
        other[1,a]=1000
        if np.any(abs(j)+dj>=other):
            raise AssertionError("Other thermal constraint binds")
        amp=abs(j[:,1,a])
        if not np.all(np.diff(amp)*(-1 if a else 1)>0):
            raise AssertionError("Monotonicity check failed")
        margins.append(float((abs(amp-lim)-dj[:,1,a]).min()))
        beta=max(beta,b)
        if not a:
            curve=amp.tolist()
            nominal=float(abs(amp-lim).min())
    # Attainable common high-load corner at wider uncertainty, not an outer bound.
    plus=net.delta(pre,10.)
    corners=[]
    for a in [None,0,1]:
        w,j,_=f.solve(net.loads(x[mid:mid+1],a)+plus[mid:mid+1])
        corners.append(bool(f.safe(w,j)[0]))
    if not corners[0]:
        raise AssertionError("Invalid high corner")
    # Sweep the promise at a second uncertainty level. A passing envelope
    # suffices. For impossibility use one actual realization with both actions unsafe.
    wide_ok=[]
    actual_ok=[]
    wide_slack=[]
    ok,_,(wv,wi,wdv,wdi,_)=safe_labels(net,pre,10.)
    if not ok.all():
        raise AssertionError("Wide pre-state not certified")
    wide_vgap=float((((abs(wv)-wdv)[:,2:,0])[~heavy].min()-
                     ((abs(wv)+wdv)[:,2:,0])[heavy].max())/(2*E))
    if wide_vgap<=PU_ERR:
        raise AssertionError("Voltage decoder lost its margin")
    if not (np.max((abs(wv)+wdv)[:,2:,0][heavy])/E+PU_ERR<.994
            <np.min((abs(wv)-wdv)[:,2:,0][~heavy])/E-PU_ERR):
        raise AssertionError("Fixed voltage threshold failed")
    for a in (0,1):
        z=net.loads(x,a)
        ok,_,(_,wa,_,wr,_)=safe_labels(net,z,10.)
        wide_ok.append(ok)
        wide_slack.append(lim-abs(wa[:,1,a])-wr[:,1,a])
        actual_ok.append(f.safe(*f.solve(z+plus)[:2]))
    gap_rows=[]
    for g in range(1,k+1,2):
        low=(k-g)//2
        valid=abs(2*x.sum(1)-k)>=g
        guaranteed=bool(np.all(np.where(x.sum(1)>mid,wide_ok[1],wide_ok[0])[valid]))
        infeasible=bool(np.any((~actual_ok[0]&~actual_ok[1])[valid]))
        if guaranteed==infeasible:
            raise AssertionError("Wide uncertainty not resolved")
        slack=float(np.where(x.sum(1)>mid,wide_slack[1],wide_slack[0])[valid].min())
        gap_rows.append(dict(g=g,meters=gap_cost(k,g),
                             wide_feasible=guaranteed,wide_margin_lb_A=slack,
                             margin_A=min(lim-curve[low],curve[k-low]-lim)))
    return dict(k=k,n=net.n,limit_A=lim,beta=beta,paths=paths,source_error_A=flip,
                safe_margin_A=nominal,box_margin_A=min(margins),
                amp_half_A=amp_half,amp_lb_A=amp_min,volt_half_pu=volt_half,volt_lb_pu=volt_min,
                current_sites=k if amp_min>AMP_ERR else None,voltage_sites=k,
                current_threshold_A=float(((y-ir)[heavy].min()+(y+ir)[~heavy].max())/2),
                voltage_threshold_pu=float(((u-vr)[~heavy].min()+(u+vr)[heavy].max())/2),
                high_corner_pass=corners,curve_A=curve,gaps=gap_rows,
                wide_voltage_lb_pu=wide_vgap)


def triangle():
    """Three interchangeable sites. Minimum edge multicut exceeds path packing."""
    f=Feeder(Tree("tripod",(-1,0,1,1,1),(1.,3.,40.,40.,40.)))
    f.limit[:]=1000.
    f.limit[2:]=52.
    load=np.zeros((3,5,3))
    load[:,2:,0]=9000-7000*np.eye(3)
    load[:,2:,1:]=1000.
    delta=np.zeros_like(load)
    delta[:,2:]=100.
    post=np.repeat(load[:,None],3,axis=1)
    post[:,:,2:,0]+=6000*np.eye(3)
    m=f.evaluate(load,delta,post,np.broadcast_to(delta[:,None],post.shape))
    if not (np.array_equal(m["guaranteed"],np.eye(3)) and np.array_equal(~m["fails"],np.eye(3))):
        raise AssertionError("Tripod labels")
    i=f.solve(load)[1]
    paths=[np.flatnonzero(abs(i[a]-i[b]).max(1)>1.e-8).tolist()
           for a,b in combinations(range(3),2)]
    obs=exhaustive_projection((abs(i[:,2:,0])<24).astype(int),range(3))
    if (len(obs)!=2 or any(set(p).isdisjoint(q) for p,q in combinations(paths,2))
        or not ((m["current"]+m["current_radius"]+1)[:,6::3][np.eye(3,dtype=bool)]<24).all()
        or not ((m["current"]-m["current_radius"]-1)[:,6::3][~np.eye(3,dtype=bool)]>24).all()):
        raise AssertionError("Tripod coverage")
    return dict(paths=paths,packing=1,minimum=len(obs),edges=[i+2 for i in obs])


def explicit_pair():
    net=Pairs(1,5)
    x=bits(1)
    z=net.loads(x)
    i=net.grid.solve(z)[1]
    pair=[]
    for h in range(2):
        actions=[]
        for a in (0,1):
            v,j,_=net.grid.solve(net.loads(x[h:h+1],a))
            actions.append(dict(phase="AB"[a],amps=abs(j[0,3]).tolist(),
                                passed=bool(net.grid.safe(v,j)[0])))
        pair.append(dict(state=h,watts=z[h].tolist(),source_real_imag=np.stack(
            (i[h,0].real,i[h,0].imag),axis=1).tolist(),U=abs(i[h,3]).tolist(),actions=actions))
    return pair


def csv_file(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as h:
        writer=csv.DictWriter(h,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    records=[local(k,n,t,e) for n in SIZES for t in SHAPES
             for e in (0.,.08) for k in range(1,9)]
    shared_rows=[shared(k) for k in ODD]
    skew=[local(4,65,"binary",.08,x) for x in (.01,.05,.1,.25,.5,1.)]
    checks=[]
    for k in range(1,10):
        x=bits(k)
        assert len(exhaustive_projection(x,range(len(x))))==k
        if k%2:
            for g in range(1,k+1,2):
                keep=x[abs(2*x.sum(1)-k)>=g]
                selected=exhaustive_projection(keep,2*keep.sum(1)>k)
                assert len(selected)==gap_cost(k,g)
                checks.append([k,g,len(keep),selected])
    obj=dict(local=records,shared=shared_rows,skew=skew,triangle=triangle(),
             witness=explicit_pair(),projections=checks)
    (OUT/"results.json").write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    csv_file("independent.csv",records)
    csv_file("shared.csv",[{k:v for k,v in row.items() if k not in ("curve_A","gaps","paths")}
                           for row in shared_rows])
    csv_file("promise.csv",[dict(k=row["k"],**part) for row in shared_rows for part in row["gaps"]])
    print("Independent",len(records),sum(r["states"] for r in records),
          max(r["source_span_A"] for r in records),max(r["beta"] for r in records))
    print("Skew",[(r["skew"],r["source_magnitude_half_A"]) for r in skew])
    for r in shared_rows:
        print(r["k"],r["current_sites"],r["safe_margin_A"],r["box_margin_A"],r["high_corner_pass"])
    print(obj["triangle"],obj["witness"][0])


if __name__=="__main__":
    main()
