"""Build reusable validated menus and message supports, before policy optimization."""
import json
from pathlib import Path
import numpy as np
from gridlimits import E, Tube, read_data
from gridlimits.physics import build
from gridlimits.ramp import ladder
from evals.fidelity.study import OLD, ROOT, input_pairs, pair_data
from evals.predictability.outcomes import actions
from evals.validity_information.config import decide, split

OUT=ROOT/"outputs"/"stage10"
VALID=ROOT/"inputs"/"validity"
SOURCES=(.98,1.,1.02)
RHO=.01
EPS=.001
STEPS=10


def save(name,obj):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/(name+".json")).write_text(json.dumps(obj,allow_nan=False,indent=1),encoding="utf8")


def groups(net,p,kind,pairs):
    if kind=="mixed":
        batch=[r for r in pairs if r["net"]==net.label and r["style"]==p["style"]]
        if batch:
            s=pair_data(net,p,batch)
            yield 0.,s,np.repeat([int(r["hour"]) for r in batch],2),np.tile([0,1],len(batch))
    else:
        s=Tube(build(net)).demand()
        _,wins=split(net.label)
        for j,(a,b) in enumerate(wins):
            yield (.04 if len(wins)==1 else .01*j),s[a:b],np.full(b-a,a+1),np.arange(a+1,b+1)


def menu(f,s,p):
    pt=f.point(s)
    y=abs(pt.v.reshape(len(s),-1,3))/E
    certified,_,dv,_=f.enclose(pt,pt,abs(s)*RHO)
    dy=dv.reshape(len(s),-1,3)/E+EPS
    pre,levels=ladder(f,s,p["node"],p["power"],steps=STEPS,rho=RHO)
    assert (pre==certified).all()
    safe0,bad0,_,_=f.enclose(pt,pt,abs(s)*0)
    if not (safe0|bad0).all():
        raise ArithmeticError("unresolved nominal background")
    nominal=np.array([decide(z,p) for z in y[:,p["site"]]])
    ok=np.ones(len(s),bool)
    # Only cases not already covered need an independent zero-radius ramp.
    ids=np.flatnonzero(levels[np.arange(len(s)),nominal]<STEPS)
    if len(ids):
        _,exact=ladder(f,s[ids],p["node"],p["power"],steps=STEPS,rho=0.,strict=True)
        ok[ids]=exact[np.arange(len(ids)),nominal[ids]]==STEPS
    records=[]
    for i in range(len(s)):
        a=p["site"]
        possible=actions(y[i,a],p,dy[i,a].max())
        z=y[i,0,0]
        radius=dy[i,0,0]
        records.append(dict(levels=levels[i].tolist(),nominal=int(nominal[i]),
            pre_cert=bool(pre[i]),pre_ok=bool(safe0[i]),
            static_ok=bool(ok[i]),base=sorted(possible),root_pu=float(z),
            lo=float(z-radius),hi=float(z+radius)))
    return records


def datasets():
    old=json.loads((VALID/"plans.json").read_bytes())
    pairs=input_pairs()
    last=json.loads((OLD/"plans.json").read_bytes())
    for area in ("Rural","Urban"):
        for net in read_data(area)[0]:
            for kind,plans in (("mixed",last),("drift",old)):
                for p in [z for z in plans if z["name"]==net.label]:
                    for dr,s,g,sub in groups(net,p,kind,pairs):
                        yield net,p,kind,dr,s,g,sub


def main():
    rows=[]
    for net,p,kind,dr,s,g,sub in datasets():
        for source in SOURCES:
            f=Tube(build(net,"rated",dr,source))
            for group,index,z in zip(g,sub,menu(f,s,p),strict=True):
                rows.append(dict(kind=kind,net=net.label,style=p["style"],group=int(group),
                    index=int(index),source=source,dr=dr,W=p["power"],**z))
        print(net.label,p["style"],dr,len(rows),flush=True)
    save("menus",rows)


if __name__=="__main__":
    main()
