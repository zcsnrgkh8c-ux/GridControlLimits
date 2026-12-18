"""Compare 01, 05 and 09 with unchanged decisions and declared stress variants."""
import csv
import json
from pathlib import Path
import numpy as np
from gridlimits import E, EMF, Tube, read_data
from gridlimits.physics import MODES, TABLE, carson, build
from evals.min_information.exact import states
from evals.min_information.validate import negative
from evals.margin_information.capacity import solve_case
from evals.margin_information.study import refine
from evals.margin_information.frontier import trace
from evals.validity_information.config import decide
from gridlimits.ramp import ladder

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs"/"fidelity"
OLD=ROOT/"inputs"/"predictability"


def table(name,rows):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def two_bus(group,r,mode):
    scale={"low":.98,"high":1.02}.get(mode,1.)
    emf=EMF/E*230*scale
    T=np.vstack((np.eye(3),-np.ones(3)))
    z=np.eye(3)*(r+.4j*r)
    if mode!="original":
        z=T.T@carson(TABLE[10][0],10,spacing=.30)@T*r/TABLE[10][0]
    limit=80 if mode in ("original","coupled") else 75
    levels=np.arange(0,18001,25)
    p=states(group)[:,None,None,:]+np.eye(3)[None,:,None,:]*levels[None,None,:,None]
    v=emf
    for _ in range(100):
        i=np.conj(p/v)
        u=emf-i@z.T
        if abs(u-v).max()<1.e-9:
            break
        v=u
    else:
        raise ArithmeticError("two bus")
    if abs(p-u*i.conj()).max()>1.e-4:
        raise ArithmeticError("two bus residual")
    ok=(abs(u).min(-1)>=.95*230)&(abs(u).max(-1)<=1.05*230)&(abs(i).max(-1)<=limit)&(negative(u)<=.02)
    if mode!="original":
        ok &= abs(i.sum(-1))<=limit
    if not ok[:,:,0].all() or ok[:,:,-1].any():
        raise ArithmeticError("two bus boundaries")
    cap=(np.cumprod(ok,axis=2).sum(2)-1)*25
    y=abs(u[:,0,0,:])/230
    # For every subset with a common admissible reading require a common action.
    robust=cap.max(1).min()
    for subset in range(1,8):
        ids=[k for k in range(3) if subset>>k&1]
        if (np.ptp(y[ids],axis=0)<=.004).all():
            robust=min(robust,cap[ids].min(0).max())
    return dict(group=group,mode=mode,R=r,full_W=cap.max(1).min(),voltage_W=robust,
                fixed_W=cap.min(0).max(),all_overlap=int((np.ptp(y,axis=0)<=.004).all()))


def margin(n,mode):
    c=build(n,mode)
    if c.reserve(n.powers).min()<=0:
        raise ArithmeticError("unsafe initial load")
    d=solve_case(c,n,"remote")
    fail=refine(c,n,d)
    end=int(fail.max(1).min())
    y,_=c.solve(n.powers)
    path=trace(fail,y,.002)
    return dict(net=n.label,mode=mode,first_impossible_W=end,
                first_meter_W=path[1]["start"] if len(path)>1 else "",
                last_count=path[-1]["cost"] if path[-1]["cost"] is not None else "inf",
                steps=json.dumps([[q["start"],q["cost"]] for q in path]),
                node=int(d["ids"][0]),hour=int(fail.max(1).argmin()+1),
                cause=("low","high","transformer","line")[d["reason"][fail.max(1).argmin(),fail[fail.max(1).argmin()].argmax()]])


def pair_data(n,p,rows):
    f=Tube(build(n))
    cases=[]
    for r in rows:
        a=n.powers[int(r["hour"])-1].copy()
        b=a.copy()
        b[n.buses.index(r["bus"]),int(r["phase"])]+=float(r["inc_W"])
        cases.extend([a,b])
    return np.array(cases)[:,f.c.active].reshape(len(cases),-1)


def pair_status(n,p,s,mode):
    f=Tube(build(n,mode))
    pt=f.point(s)
    pre=f.enclose(pt,pt,abs(s)*0)[0]
    y=abs(pt.v.reshape(len(s),-1,3)[:,p["site"]])/E
    actions=np.array([decide(v,p) for v in y])
    feasible=ladder(f,s,p["node"],p["power"],steps=16,strict=True)[1]==16
    result=feasible[np.arange(len(s)),actions]
    return pre.reshape(-1,2),result.reshape(-1,2),actions.reshape(-1,2),feasible


def input_pairs():
    with (OLD/"continuous.csv").open(encoding="utf-8-sig") as fp:
        return [r for r in csv.DictReader(fp) if r["local"]=="1" and r["constructive"]=="1" and r["h"]=="1"]


def main():
    table("stage01",[two_bus(g,r,m) for g in ("I","II") for m in MODES[:-1] for r in (.05,.01)])
    rows=input_pairs()
    plans=json.loads((OLD/"plans.json").read_bytes())
    results,details=[],[]
    for area in ("Rural","Urban"):
        for n in read_data(area)[0]:
            if n.label in ("Rural_T58808","Urban_T31614"):
                for mode in MODES:
                    rec=margin(n,mode)
                    results.append(rec)
                    print(n.label,mode,rec["steps"],flush=True)
                table("stage05",results)
            for p in [p for p in plans if p["name"]==n.label]:
                batch=[r for r in rows if r["net"]==n.label and r["style"]==p["style"]]
                if not batch:
                    continue
                s=pair_data(n,p,batch)
                for mode in MODES:
                    pre,ok,actions,good=pair_status(n,p,s,mode)
                    for i,r in enumerate(batch):
                        status=("pre" if not pre[i].all() else "mixed" if ok[i,0]!=ok[i,1]
                                else "both_safe" if ok[i,0] else "both_fail")
                        details.append(dict(net=n.label,style=p["style"],hour=r["hour"],mode=mode,
                            status=status,first_action=actions[i,0],second_action=actions[i,1],
                            common=int((good[2*i]&good[2*i+1]).any())))
                table("stage09",details)
    assert len(details)==296*len(MODES) and len(results)==2*len(MODES)


if __name__=="__main__":
    main()
