"""Independent support and budget checks, no production solver or selector calls."""
from collections import defaultdict
import json
import numpy as np
import pandas as pd
from .build import OUT,save


def load(k):
    return json.loads((OUT/(k+".json")).read_bytes())


def key(r):
    return tuple(r[k] for k in ("kind","net","style","group"))


def main():
    instances=defaultdict(list)
    for r in load("menus"):
        instances[key(r)].append(r)
    assert len(instances)==392 and sum(map(len,instances.values()))==8112
    tables={}
    for r in load("decoders"):
        tables[key(r),r["mode"]]={(a,k):(b,z) for a,k,b,z in r["mapping"]}
    checked=0
    totals={}
    for group,records in instances.items():
        for mode in ("abstain","curtail","update","low","high","both"):
            cuts={"low":[.99],"high":[1.01],"both":[.99,1.01]}.get(mode,[])
            table=tables[group,mode]
            worst=[]
            compatible=defaultdict(list)
            for r in records:
                values=[r["lo"],r["hi"]]+[v for v in cuts if r["lo"]<=v<=r["hi"]]
                bands={int(np.searchsorted(cuts,v,side="right")) for v in values}
                z=[]
                for b in bands:
                    for a in r["base"]:
                        action,lvl=table[a,b]
                        assert 0<=lvl<=r["levels"][action]
                        if lvl:
                            assert r["pre_cert"]
                        compatible[a,b].append(r["levels"])
                        z.append(lvl)
                        checked+=1
                worst.append(min(z)*round(r["W"]*100))
            assert table.keys()==compatible.keys()
            for (a,b),levels in compatible.items():
                act,lvl=table[a,b]
                cap=np.min(levels,axis=0)
                if cap[a]==10:
                    assert (act,lvl)==(a,10)
                elif mode=="abstain":
                    assert lvl==0
                elif mode=="curtail":
                    assert act==a and lvl==cap[a]
                else:
                    assert lvl==cap.max()
            totals[group,mode]=sum(worst)
    curves=pd.read_csv(OUT/"frontier.csv")
    allocation={(r["kind"],r["bits"]):r["ids"] for r in load("allocations")}
    modes=("update","low","high","both")
    for kind,frame in curves.groupby("kind"):
        front={0:0}
        order=[tuple(z) for z in load(kind+"_order")]
        for g in order:
            options=[(len(instances[g])*cost,totals[g,m]) for cost,m in zip((0,1,1,2),modes)]
            next_points={}
            for b,gain in front.items():
                for c,y in options:
                    next_points[b+c]=max(next_points.get(b+c,-1),gain+y)
            front={}
            peak=-1
            for b,gain in sorted(next_points.items()):
                if gain>peak:
                    front[b]=peak=gain
        assert front==dict(zip(frame.bits,frame.served_mW))
        for b,y in front.items():
            ids=list(map(int,allocation[kind,b]))
            assert len(ids)==len(order)
            assert sum(len(instances[g])*(0,1,1,2)[i] for g,i in zip(order,ids))==b
            assert sum(totals[g,modes[i]] for g,i in zip(order,ids))==y
    result=dict(groups=len(instances),observations=checked,frontier=len(curves),
                background_uncertified=sum(not r["pre_cert"] for rows in instances.values() for r in rows),
                changes_check=load("dss"))
    save("audit",result)
    print(result)


if __name__=="__main__":
    main()
