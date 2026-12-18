"""Offline certificates and causal-history counterexamples, not field instructions."""
import numpy as np
from .config import SEED,EPS,KAPPA,load,save,table,networks,split,decide
from .lifetime import upper_samples,repair
from .tighten import refine
from .replay import NAMES,tally


def true_readings(rec):
    idx=int(rec["net"].split("_T")[1])
    rng=np.random.default_rng([SEED,0,idx,rec["first"]-1])
    return np.array(rec["y"])-rng.uniform(-EPS,EPS,(rec["n"],3))


def histories(replay,plans):
    # Only an ex post check of identifiability. The detector never sees these pairs.
    rows=[]
    for x in replay:
        if not x["event"] or x["event"]<2:
            continue
        p=next(q for q in plans if (q["name"],q["style"])==(x["net"],x["style"]))
        for lead in range(1,min(3,x["event"]-1)+1):
            t=x["event"]-lead
            for y in replay:
                if (y["net"],y["style"])!=(x["net"],x["style"]):
                    continue
                if (y["event"] and y["event"]<=t+3) or t+3>y["n"]:
                    continue
                a,b=true_readings(x)[:t],true_readings(y)[:t]
                gap=float(abs(a-b).max()/2)
                if gap>=EPS-1.e-9:
                    continue
                middle=(a+b)/2
                acts=[decide(z,p) for z in middle]
                if all(y["feasible"][j][a] and x["feasible"][j][a] for j,a in enumerate(acts)):
                    rows.append(dict(net=x["net"],style=x["style"],left=x["first"],right=y["first"],
                                     prefix=t,lead=lead,kind=x["kind"],half_gap=gap,
                                     readings=middle.tolist(),actions=acts))
    return sorted(rows,key=lambda x:-x["prefix"])


def decoder(y,r,safe,site):
    # A unless the observation is in one of the boxes where A was not certified.
    trigger=~safe[:,0]
    opposite=~safe[:,1]
    lo,hi=y[:,site]-r[:,site],y[:,site]+r[:,site]
    for a,b in zip(lo[trigger],hi[trigger]):
        if (np.maximum(a,lo[opposite])<=np.minimum(b,hi[opposite])).all(1).any():
            raise ArithmeticError("Incompatible rule")
    return [dict(hour=int(k+1),low=lo[k].tolist(),high=hi[k].tolist())
            for k in np.flatnonzero(trigger)]


def collision(net,p,sl,all_nodes):
    y,r,bad,tt,_=upper_samples(net,p,sl,.01,.04,True)
    a=np.flatnonzero(bad[:,0])
    b=np.flatnonzero(bad[:,1])
    subset=slice(None) if all_nodes else slice(p["site"],p["site"]+1)
    g=(abs(y[a,None,subset]-y[b,subset])+r[a,None,subset]+r[b,subset]).max((2,3))*.5
    if g.min()>EPS:
        return None
    horizon=sl.stop-sl.start
    dt=np.maximum(tt[a,None],tt[b])
    first=int(dt[g<=EPS].min())
    i,j=np.unravel_index(np.where(dt<=first,g,np.inf).argmin(),g.shape)
    return dict(net=net.label,style=p["style"],all_nodes=all_nodes,first=sl.start+1,
                hour_A_bad=int(sl.start+tt[a[i]]+1),hour_B_bad=int(sl.start+tt[b[j]]+1),
                corner_A_bad=int(a[i]//horizon),corner_B_bad=int(b[j]//horizon),
                half_gap=float(g[i,j]),read_A=y[a[i],p["site"]].tolist(),read_B=y[b[j],p["site"]].tolist())


def main():
    plans=load("plans")
    replay=load("replay")
    aud=load("audit")
    refined=load("refined")
    examples=histories(replay,plans)
    save("histories",examples)
    ticks=[]
    for i,(q,z) in enumerate(zip(replay,refined,strict=True)):
        assert q["first"]==z["first"] and q["net"]==z["net"] and q["style"]==z["style"]
        if q["event"] and q["event"]<z["rule_lo"]:
            raise AssertionError("Replay contradicts proof")
        for j in range(q["n"]):
            ticks.append(dict(window=i+1,net=q["net"],style=q["style"],hour=j+q["first"],
                              first_event=int(j+1==q["event"]),action="AB"[q["actions"][j]],
                              safe_A=q["feasible"][j][0],safe_B=q["feasible"][j][1],
                              R_change=q["resistance"][j],
                              **{"V"+a:q["y"][j][k] for k,a in enumerate("ABC")},
                              **{a:q["alerts"][k][j] for k,a in enumerate(NAMES)}))
    table("hourly",ticks)
    cases=[]
    pairs=[]
    for net in networks():
        for k,item in enumerate(refined):
            if item["net"]!=net.label or item["status"] not in ("update","add","unresolved"):
                continue
            p=next(q for q in plans if q["name"]==net.label and q["style"]==item["style"])
            sl=slice(item["first"]-1,item["last"])
            if item["status"] in ("add","unresolved"):
                for all_nodes in [False,True]:
                    pair=collision(net,p,sl,all_nodes)
                    if pair is not None:
                        pairs.append(pair)
            if item["status"]=="unresolved":
                continue
            row,y,r,safe=refine(net,p,sl,aud[k])
            assert row["status"]==item["status"]
            site=p["site"] if item["status"]=="update" else net.buses.index(item["alternate"])
            cases.append(dict(net=item["net"],style=p["style"],first=sl.start+1,last=sl.stop,
                              bus=net.buses[site],site=site,power=p["power"],kind=item["status"],
                              triggers=decoder(y,r,safe,site)))
    save("rules",cases)
    save("collisions",pairs)
    print(len(cases),"alternative rules",len(examples),"histories",len(ticks),"samples")
    print([(x["net"],x["first"],x["all_nodes"],x["half_gap"]) for x in pairs])


if __name__=="__main__":
    main()
