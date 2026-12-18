"""Independent power-flow checks in one isolated OpenDSS context."""
import json
import numpy as np
from gridlimits.worker import _get_dss_on_worker, _run_on_dss_thread
from evals.radial_information.dss_check import build, flow
from .model import Pairs, SHAPES, SIZES, ODD, OUT, bits, reference_limit, representatives


def verify(dss,net,states,noise=False):
    f=net.grid
    if not net.local:
        f.limit[1]=reference_limit()
    c,cmd=build(dss,net.tree)
    n=0
    max_v=max_i=max_p=max_complex=0.
    s0=[]
    points=[]
    observations=[]
    if net.local:
        actions=[None,states,states^np.eye(net.k,dtype=int)[-1]]
    else:
        actions=[None,0,1]
    for a,act in enumerate(actions):
        requests=net.loads(states,act)
        if noise:
            requests+=net.delta(requests,10.)
        v,i,_=f.solve(requests)
        for h,p in enumerate(requests):
            vm,im,dp=flow(c,cmd,p)
            c.SetActiveElement("Vsource.source")
            raw=np.array(c.ActiveCktElement.Currents)[:6]
            source=-(raw[::2]+1j*raw[1::2])
            ds=float(abs(source-i[h,0]).max())
            dv=float(abs(vm-abs(v[h])).max())
            di=float(abs(im-abs(i[h])).max())
            label=bool(f.safe(vm,im))
            if (not np.isfinite([ds,dv,di,dp]).all() or max(ds,dv,di)>1.e-5
                    or dp>.01 or label!=bool(f.safe(v[h],i[h]))):
                raise AssertionError((net.tree.name,h,a,ds,dv,di,dp))
            if a==0:
                s0.append(source)
            if noise:
                # Wide cases include the closest split and a strong-majority split.
                expected=a==0 or (a==1 and (net.k==1 or h>0))
            elif net.local:
                expected=a<2
            else:
                expected=not a or (a-1)==int(states[h].sum()*2>net.k)
            if label!=expected:
                raise AssertionError("Action conflict")
            if net.n==5 or not net.local:
                points.append([h,a,label,float(im[net.u[0] if net.local else 1].max())])
            if a==0 and not net.local:
                readings=vm[net.u,0]/230.
                if not np.all(np.where(states[h],readings+.002<.994,readings-.002>.994)):
                    raise AssertionError("Voltage bit threshold")
                observations.append([float(readings.min()),float(readings.max())])
            max_v,max_i,max_p,max_complex=max(dv,max_v),max(di,max_i),max(dp,max_p),max(ds,max_complex)
            n+=1
    span=float(np.max(abs(np.array(s0)-s0[0])))
    if span>1.e-5:
        raise AssertionError("Pre-action source phasors disagree")
    return dict(name=net.tree.name,wide=noise,solves=n,max_V=max_v,max_A=max_i,max_W=max_p,
                phasor_A=max_complex,span_A=span,points=points,voltage_extremes=observations)


def verify_all():
    dss=_get_dss_on_worker().DSS.NewContext()
    rows=[verify(dss,Pairs(1,5),bits(1))]
    for n in SIZES:
        for shape in SHAPES:
            for eta in (0.,.08):
                for k in range(1,9):
                    x=np.array([np.zeros(k,int),np.ones(k,int),np.arange(k)%2])
                    rows.append(verify(dss,Pairs(k,n,shape,eta),np.unique(x,axis=0)))
    for k in ODD:
        net=Pairs(k)
        states=representatives(k)
        rows.append(verify(dss,net,states))
        wide=states[[k//2,k//6]] if k>1 else states[:1]
        rows.append(verify(dss,net,wide,True))
    return dict(rows=rows,solves=sum(r["solves"] for r in rows),
                **{key:max(r[key] for r in rows) for key in ("max_V","max_A","max_W","phasor_A","span_A")})


if __name__=="__main__":
    data=_run_on_dss_thread(verify_all)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"dss.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    print({k:v for k,v in data.items() if k!="rows"})
