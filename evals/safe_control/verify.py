"""Re-solve selected limits and switched decisions with explicit 4x4 OpenDSS."""
from collections import defaultdict
import json
import csv
import numpy as np
from gridlimits import E, Tube, Audit, read_data, run_dss, dss_worker
from gridlimits.physics import build
from evals.fidelity.study import OUT as STRESS
from .build import OUT, save, datasets
from .policy import words


def margins(d,c,s):
    v,src=d.solve(s)
    lines=d.line_currents()
    thermal=1-(lines/c.limits).max() if c.limits is not None else 1.
    return np.array([v.min()-.9,1.1-v.max(),1-src.max()/c.net.rated,thermal]),v,src,lines


def run():
    ctx=dss_worker().DSS.NewContext()
    errors=[]
    records=[]
    def check(d,c,s,key):
        f=Tube(c)
        pt=f.point(s[c.active].reshape(1,-1))
        slack,v,i,line=margins(d,c,s)
        ids=np.flatnonzero(c.net.length_km)
        dv=float(abs(v-abs(pt.v).reshape(-1,3)/E).max())
        di=float(max(abs(i-abs(f.root(pt.i))).max(),abs(line[ids]-abs(c.currents(pt.i)[0,ids])).max()))
        if dv>1.e-7 or di>1.e-4 or (slack.min()>0)!=(f.slack(pt).min()>0):
            raise ArithmeticError((key,dv,di,slack,f.slack(pt)))
        errors.append((dv,di))
        records.append([*key,slack.min(),dv,di])
        return slack.min()
    with (STRESS/"stage05.csv").open(encoding="utf-8-sig") as f:
        cases=list(csv.DictReader(f))
    for area in ("Rural","Urban"):
        for n in read_data(area)[0]:
            for r in [x for x in cases if x["net"]==n.label]:
                c=build(n,r["mode"])
                d=Audit(ctx,n,c)
                end=int(r["first_impossible_W"])
                for power in (end-1,end):
                    margins_ab=[]
                    for a in (0,1):
                        s=n.powers[int(r["hour"])-1].copy()
                        s[int(r["node"]),a]+=power
                        margins_ab.append(check(d,c,s,("05",n.label,r["mode"],power,a)))
                    assert (max(margins_ab)>0)==(power<end)
    num05=len(errors)
    maps={}
    for z in json.loads((OUT/"decoders.json").read_bytes()):
        if z["mode"]=="both":
            maps[(z["kind"],z["net"],z["style"],z["group"])]={
                (a,b):(phase,k) for a,b,phase,k in z["mapping"]}
    menu=defaultdict(list)
    for r in json.loads((OUT/"menus.json").read_bytes()):
        menu[(r["kind"],r["net"],r["style"],r["group"],r["index"])].append(r)
    checked=set()
    changes=0
    for n,p,kind,dr,s,groups,subs in datasets():
        for source in (.98,1.,1.02):
            c=build(n,"rated",dr,source)
            d=None
            for j,(g,sub) in enumerate(zip(groups,subs)):
                key=(kind,n.label,p["style"],int(g))
                r=next(x for x in menu[(*key,int(sub))] if x["source"]==source)
                for word in words(r,"both"):
                    a,k=maps[key][word]
                    if not k:
                        continue
                    sample=(n.label,p["style"],source,a!=word[0],k==10)
                    if sample in checked:
                        continue
                    checked.add(sample)
                    if d is None:
                        d=Audit(ctx,n,c)
                    request=np.zeros((len(n.parent),3),complex)
                    request[c.active]=s[j].reshape(-1,3)
                    request[p["node"],a]+=p["power"]*k/10
                    slack=check(d,c,request,("10",n.label,source,k,a))
                    assert slack>0
                    changes+=a!=word[0]
    with (OUT/"dss.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("stage","net","mode_or_source","W_or_level","phase","margin","error_pu","error_A"))
        w.writerows(records)
    return dict(stage05=num05,stage10=len(errors)-num05,changes=changes,
                max_pu=max(x[0] for x in errors),max_A=max(x[1] for x in errors))


if __name__=="__main__":
    result=run_dss(run)
    save("dss",result)
    print(result)
