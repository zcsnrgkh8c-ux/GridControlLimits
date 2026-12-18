"""Independent OpenDSS spot checks of power, sensor values, bounds and decisions."""
import json
import math
import numpy as np
from gridlimits.worker import _get_dss_on_worker, _run_on_dss_thread
from .network import CASES, E, ERR, OUT, TREES, Feeder
from .scale import extended, inputs as scenarios


def build(dss,t):
    def command(text):
        dss.Text.Command=text

    def seq(k):
        r=t.r[k]/1000
        r0=r*(1+3*t.mutual)
        return f"r1={r:.14f} x1={.4*r:.14f} r0={r0:.14f} x0={.4*r0:.14f}"

    command("clear")
    command("set defaultbasefrequency=50")
    command(f"new circuit.radial phases=3 bus1=b0 basekv={E*math.sqrt(3)/1000:.14f} pu=1")
    command("edit vsource.source "+seq(0))
    for j in range(1,len(t.parent)):
        command(f"new Line.l{j} phases=3 bus1=b{t.parent[j]} bus2=b{j} length=1 units=km "
                +seq(j)+" c1=0 c0=0")
        for a in range(3):
            command(f"new Load.p{j}_{a} phases=1 bus1=b{j}.{a+1} conn=wye kv=.23 "
                    "kw=.05 kvar=0 model=1 vminpu=.7 vmaxpu=1.3")
    command("set maxiterations=150 tolerance=0.00000000001")
    return dss.ActiveCircuit,command


def flow(c,command,p):
    for j in range(1,len(p)):
        for a in range(3):
            command(f"edit Load.p{j}_{a} kw={p[j,a]/1000:.12f} kvar=0")
    command("solve")
    if c.NumBuses!=len(p) or not c.Solution.Converged:
        raise ArithmeticError("Failed DSS solve")
    va=[]; ia=[]; dp=0.
    for j in range(len(p)):
        c.SetActiveBus(f"b{j}")
        if tuple(c.ActiveBus.Nodes)!=(1,2,3):
            raise ValueError("Unexpected phase order")
        va.append(c.ActiveBus.VMagAngle[::2].copy())
        c.SetActiveElement(f"Line.l{j}" if j else "Vsource.source")
        ia.append(c.ActiveCktElement.CurrentsMagAng[:6:2].copy())
        if j:
            for a in range(3):
                c.SetActiveElement(f"Load.p{j}_{a}")
                dp=max(dp,abs(sum(c.ActiveCktElement.Powers[::2])*1000-p[j,a]))
    return np.asarray(va),np.asarray(ia),float(dp)


def verify():
    dss=_get_dss_on_worker().DSS.NewContext()
    rng=np.random.default_rng(20261218)
    series=[]
    larger=[extended(n,k) for n in (33,65,129) for k in ("split","spine","short")]
    noise={}
    for t in [*CASES,*larger,TREES[0].with_trunk(13.29),TREES[0].with_trunk(13.31)]:
        c,command=build(dss,t)
        f=Feeder(t)
        trial=t.r[1] in (13.29,13.31)
        s,d,post,dr=scenarios(f.n)
        if f.n not in noise:
            noise[f.n]=np.stack([np.zeros_like(s),d,-d,*[rng.uniform(-1,1,s.shape)*d for _ in range(2)]])
        delta=noise[f.n]
        if trial:
            extra=d.copy()
            extra[1]*=np.array([0,-1,1])
            extra[2]*=np.array([0,1,-1])
            delta=extra[None]
        whole=np.concatenate((s[:,None],post),axis=1)
        rad=np.concatenate((d[:,None],dr),axis=1)
        inputs=whole+delta[:,:,None]
        refv,refi,_=f.solve(inputs)
        cv,ci,rv,ri,_=f.enclose(whole,rad)
        labels=f.safe(refv,refi)
        metrics=[]
        pair=[]
        for idx in np.ndindex(inputs.shape[:3]):
            k,h,a=idx
            v,i,dp=flow(c,command,inputs[idx])
            dv=float(abs(v-abs(refv[idx])).max())
            di=float(abs(i-abs(refi[idx])).max())
            if (dv>1e-5 or di>1e-5 or dp>.01 or not np.isfinite([dv,di,dp]).all()
                    or f.safe(v,i)!=labels[idx] or labels[idx]!=labels[0,h,a]
                    or np.any(abs(v-abs(cv[h,a]))>rv[h,a]+1e-5)
                    or np.any(abs(i-abs(ci[h,a]))>ri[h,a]+1e-5)):
                raise AssertionError((t.name,idx,dv,di,dp))
            if not a:
                choice=0 if i[0,0]<35 else (1 if i[0,1]<35 else 2)
                if not labels[k,h,choice+1] or np.min(abs(i[0,:2]-35))<=1:
                    raise AssertionError("Source current rule")
                if trial and h in (1,2):
                    pair.append(v[7]/E)
            metrics.append((dv,di,dp))
        peak=np.max(metrics,axis=0).tolist()
        rec=dict(case=t.name,R=t.r[1],n=len(metrics),max_dV=peak[0],max_dA=peak[1],max_dW=peak[2])
        if trial:
            half=float(abs(pair[0]-pair[1]).max()/2)
            if (half>ERR)!=(t.r[1]>13.30):
                raise AssertionError("DSS collision mismatch")
            rec.update(pair=np.array(pair).tolist(),half_gap=half)
        series.append(rec)
    return dict(seed=20261218,rows=series,total=sum(x["n"] for x in series),
                **{key:max(x[key] for x in series) for key in ("max_dV","max_dA","max_dW")})


if __name__=="__main__":
    result=_run_on_dss_thread(verify)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"dss.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print({k:v for k,v in result.items() if k!="rows"})
    print(result["rows"][-2:])
