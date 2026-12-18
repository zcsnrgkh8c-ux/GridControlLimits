"""Cross-check analytic AC results, admissible actions, and physical perturbations."""
import json, math
import numpy as np
from gridlimits.worker import _get_dss_on_worker,_run_on_dss_thread
from .exact import E,I,EPS,PH,X_R,OUT,states,voltage,ceiling,best,certified

ROT=np.exp(2j*np.pi/3)
SOURCE=E*np.array([1.,ROT**2,ROT])
CASES={"ideal":(0.,1.,[0,0,0]),"neutral":(.15,1.,[0,0,0]),
       "pf":(0.,.95,[0,0,0]),"asym":(0.,1.,[180,-120,60]),
       "combined":(.15,.95,[180,-120,60])}


def solve(r,p,neutral,pf):
    # Kron-reduced neutral model. Check the AC residual, not just the iteration count.
    z=r*(1+1j*X_R)
    s=p*(1+1j*math.tan(math.acos(pf)))
    v=np.broadcast_to(SOURCE,s.shape)
    for _ in range(40):
        i=np.conj(s/v)
        w=SOURCE-z*(i+neutral*i.sum(axis=-1,keepdims=True))
        if np.max(np.abs(w-v))<1e-10:
            break
        v=w
    else:
        raise ArithmeticError("Unconverged, no classification")
    i=np.conj(s/w)
    residual=np.max(np.abs(w+z*(i+neutral*i.sum(axis=-1,keepdims=True))-SOURCE))
    if residual>1e-8:
        raise ArithmeticError("Kirchhoff residual")
    return w,i


def negative(v):
    a,b,c=np.moveaxis(v,-1,0)
    return np.abs((a+ROT**2*b+ROT*c)/(a+ROT*b+ROT**2*c))


def classify(v,i):
    return ((np.abs(i).max(-1)<=I)&(np.abs(v).min(-1)>=.95*E)&
            (np.abs(v).max(-1)<=1.05*E)&(negative(v)<=.02))


def enumerated_y(y,err):
    # One threshold per queried phase, robust interval supports, including contacts.
    candidates=[]
    for a in range(3):
        e=np.unique(np.r_[y[:,a]-err,y[:,a]+err])
        candidates.append([(a,float(t)) for t in np.r_[e,(e[1:]+e[:-1])/2]])
    return candidates


def capacity(group,r,case):
    neutral,pf,offset=CASES[case]
    p=states(group)+offset
    pre,amps=solve(r,p,neutral,pf)
    if not classify(pre,amps).all():
        raise ArithmeticError("Initial state failed")
    levels=np.arange(0,18001,25.)
    requests=p[:,None,None,:]+np.eye(3)[None,:,None,:]*levels[None,None,:,None]
    v,i=solve(r,requests,neutral,pf)
    ok=classify(v,i)
    cap=(np.cumprod(ok,axis=2).sum(2)-1)*25.
    assert not ok[:,:,-1].any()
    y=np.abs(pre)/E
    options=enumerated_y(y,EPS)
    tests=[(t,) for a in options for t in a]
    pairs=[(s,t) for a in range(3) for b in range(a+1,3) for s in options[a] for t in options[b]]
    none=cap.min(0).max()
    one=max([none]+[certified(cap,y,EPS,t)[0] for t in tests])
    two=max([one]+[certified(cap,y,EPS,t)[0] for t in pairs])
    overlap=np.all(np.ptp(y,axis=0)<=2*EPS)
    if overlap:
        assert none==one==two
    return dict(case=case,group=group,r=r,none=float(none),one=float(one),two=float(two),
                full=float(cap.max(1).min()),common_observation=bool(overlap),
                max_vuf_accepted=float(negative(v)[ok].max()),matrix=cap.tolist(),
                reentry=int((np.diff(ok.astype(int),axis=2)>0).sum()))


def dss_check():
    """New private DSS circuit. All commands execute on the private DSS thread."""
    dss=_get_dss_on_worker().DSS.NewContext()
    rows=[]
    def cmd(s):
        dss.Text.Command=s
    for group in ("I","II"):
        for r in (.01,.05):
            cmd("clear")
            cmd("set defaultbasefrequency=50")
            cmd(f"new circuit.info bus1=source basekv={E*math.sqrt(3)/1000:.12f} pu=1 phases=3")
            cmd("edit Vsource.source r1=0.000001 x1=0.000001 r0=0.000001 x0=0.000001")
            cmd(f"new Line.link bus1=source bus2=end phases=3 length=1 units=km r1={r} r0={r} "
                f"x1={r*X_R} x0={r*X_R} c1=0 c0=0 normamps=80")
            for a in range(3):
                cmd(f"new Load.l{a} phases=1 bus1=end.{a+1} conn=wye kv=0.23 kw=2.3 kvar=0 model=1 vminpu=0.7 vmaxpu=1.3")
            cmd("set tolerance=0.0000000001 maxiterations=100")
            c=dss.ActiveCircuit
            for h,p in enumerate(states(group)):
                for action in range(3):
                    boundary=ceiling(r)-p[action]
                    for kw in ([0.] if action==0 else [])+[12000.,boundary-5,boundary+5]:
                        s=p.copy()
                        s[action]+=kw
                        for a,watts in enumerate(s):
                            cmd(f"edit Load.l{a} kw={watts/1000:.10f} kvar=0")
                        cmd("solve")
                        if not c.Solution.Converged:
                            raise ArithmeticError("DSS failure")
                        c.SetActiveBus("end")
                        mag=np.asarray(c.ActiveBus.VMagAngle)[::2]
                        c.SetActiveElement("Line.link")
                        amps=np.asarray(c.ActiveCktElement.CurrentsMagAng)[:6:2]
                        for a,watts in enumerate(s):
                            c.SetActiveElement(f"Load.l{a}")
                            if abs(sum(c.ActiveCktElement.Powers[::2])*1000-watts)>.1:
                                raise ValueError("DSS power mismatch")
                        true=voltage(r,s)
                        dv=float(np.max(abs(mag-true)))
                        di=float(np.max(abs(amps-s/true)))
                        good=bool(max(amps)<=I and min(mag)>=.95*E and max(mag)<=1.05*E)
                        if dv>.002 or di>.002 or good!=bool(max(s)<=ceiling(r)):
                            raise ValueError((dv,di,good,kw,s.tolist()))
                        rows.append(dict(group=group,r=r,hidden=PH[h],action=PH[action],
                                         added_W=kw,volts=mag.tolist(),amps=amps.tolist(),
                                         allowed=good,dv=dv,di=di))
    return rows


def main():
    (OUT/"checks.json").parent.mkdir(exist_ok=True)
    cases=[capacity(g,r,c) for g in ("I","II") for r in (.01,.05) for c in CASES]
    rows=_run_on_dss_thread(dss_check)
    report=dict(scenarios=cases,dss=rows,max_dv=max(x["dv"] for x in rows),max_di=max(x["di"] for x in rows))
    (OUT/"checks.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    print("OpenDSS",len(rows),report["max_dv"],report["max_di"])
    for s in cases:
        print(*(s[k] for k in ("case","group","r","one","two","full","common_observation","reentry")))


if __name__=="__main__":
    main()
