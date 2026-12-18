"""Independent OpenDSS cross-check of the AC states, actions, limits, and voltage sign changes."""
import json,math
import numpy as np
from gridlimits.worker import _get_dss_on_worker,_run_on_dss_thread
from .network import E,K,RS,RN,ERR,LIMITS,OUT,POINTS,PH,loads,flow,continuous,safe,crossing


def verify_dss():
    dss=_get_dss_on_worker().DSS.NewContext()
    def cmd(text):
        dss.Text.Command=text
    rows=[]
    roots=[crossing(u) for u in (2*ERR,0.,-2*ERR)]
    radii=sorted([*POINTS,*(q+d for q in roots for d in (-.0001,0.,.0001))])
    for kind in ("anti","independent"):
        p=loads(kind)
        for r in radii if kind=="anti" else POINTS:
            cmd("clear")
            cmd("set defaultbasefrequency=50")
            cmd(f"new circuit.fork phases=3 bus1=f basekv={E*math.sqrt(3)/1000:.14f} pu=1")
            cmd(f"edit vsource.source r1={RS} x1={K*RS} r0={RS} x0={K*RS}")
            for j,(bus,t) in enumerate([("l",r),("n",RN)]):
                cmd(f"new Line.{bus} phases=3 bus1=f bus2={bus} length=1 units=km "
                    f"r1={t:.15f} r0={t:.15f} x1={K*t:.15f} x0={K*t:.15f} "
                    f"c1=0 c0=0 normamps={LIMITS[j+1]}")
                for a in range(3):
                    cmd(f"new Load.{bus}{a} phases=1 bus1={bus}.{a+1} conn=wye kv=.23 "
                        "kw=2.3 kvar=0 model=1 vminpu=.7 vmaxpu=1.3")
            cmd("set maxiterations=100 tolerance=0.00000000001")
            c=dss.ActiveCircuit
            limit=continuous(p,r)
            for h,state in enumerate(p):
                for a in range(3):
                    for w in ([0.] if a==0 else [])+[12000.,limit[h,a]-5.,limit[h,a]+5.]:
                        x=state.copy()
                        x[0,a]+=w
                        for b,bus in enumerate("ln"):
                            for j in range(3):
                                cmd(f"edit Load.{bus}{j} kw={x[b,j]/1000:.12f} kvar=0")
                        cmd("solve")
                        if c.NumBuses!=3:
                            raise ValueError(c.AllBusNames)
                        if not c.Solution.Converged:
                            raise ValueError("DSS did not converge")
                        mags=[]
                        for bus in "fln":
                            c.SetActiveBus(bus)
                            mags.append(np.asarray(c.ActiveBus.VMagAngle)[::2].copy())
                        amps=[]
                        for element in ("Vsource.source","Line.l","Line.n"):
                            c.SetActiveElement(element)
                            amps.append(np.asarray(c.ActiveCktElement.CurrentsMagAng)[:6:2].copy())
                        for b,bus in enumerate("ln"):
                            for j in range(3):
                                c.SetActiveElement(f"Load.{bus}{j}")
                                if abs(sum(c.ActiveCktElement.Powers[::2])*1000-x[b,j])>.1:
                                    raise ValueError("DSS terminal power mismatch")
                        v,i=flow(x,r)
                        va,ia=np.array(mags),np.array(amps)
                        dv=float(abs(abs(v)-va).max())
                        di=float(abs(abs(i)-ia).max())
                        passed=bool(safe(va,ia))
                        if dv>.002 or di>.002 or passed!=bool(safe(v,i)) or passed!=bool(w<=limit[h,a]):
                            raise ValueError((kind,r,h,a,w,dv,di,passed))
                        rows.append(dict(case=kind,r=r,hidden=h,action=PH[a] if w else None,watts=float(w),
                                         volts=va.tolist(),amps=ia.tolist(),passed=passed,dv=dv,di=di))
    for t,q in zip((2*ERR,0.,-2*ERR),roots,strict=True):
        for d in (-.0001,.0001):
            row=next(x for x in rows if x["case"]=="anti" and x["r"]==q+d and not x["hidden"] and not x["watts"])
            f=(row["volts"][1][0]-row["volts"][1][1])/E-t
            assert f*d<0
    return dict(n=len(rows),max_dv=max(v["dv"] for v in rows),max_di=max(v["di"] for v in rows),rows=rows)


if __name__=="__main__":
    checks=_run_on_dss_thread(verify_dss)
    (OUT/"dss.json").write_text(json.dumps(checks,indent=2,allow_nan=False))
    print(checks["n"],checks["max_dv"],checks["max_di"])
