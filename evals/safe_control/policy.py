"""Robust decoder and exact multiple-choice budget allocation on the certificate grid."""
import json
from collections import defaultdict
import numpy as np
import pandas as pd
from .build import OUT, STEPS, save

OPTIONS=("static","abstain","curtail","update","low","high","both")
COST=dict(zip(OPTIONS,(0,0,0,0,1,1,2)))


def words(r,mode):
    # Equality is assigned to the higher band. Derive both bits from ONE value.
    cuts={"low":[.99],"high":[1.01],"both":[.99,1.01]}.get(mode,[])
    def band(x): return sum(x>=cut for cut in cuts)
    return [(a,k) for a in r["base"] for k in range(band(r["lo"]),band(r["hi"])+1)]


def unit(m):
    return round(m*1000/STEPS)


def decoder(rows,mode):
    minima={}
    for r in rows:
        for word in words(r,mode):
            minima[word]=np.minimum(minima.get(word,[STEPS,STEPS]),r["levels"])
    plan={}
    for word,v in minima.items():
        old=word[0]
        if mode=="static" or v[old]==STEPS:
            z=(old,STEPS)
        elif mode=="abstain":
            z=(old,0)
        elif mode=="curtail" or v[old]>=v[1-old]:
            z=(old,int(v[old]))
        else:
            z=(1-old,int(v[1-old]))
        plan[word]=z
    return plan


def score(rows,mode,plan):
    gain=refused=switched=risk=triggered=full=0
    for r in rows:
        choices=[plan[w] for w in words(r,mode)]
        level=min(z for _,z in choices)
        refused+=level==0
        full+=level==STEPS
        switched+=any(a!=w[0] and z>0 for w,(a,z) in zip(words(r,mode),choices))
        triggered+=any(z<STEPS or a!=w[0] for w,(a,z) in zip(words(r,mode),choices))
        risk+=any(z>r["levels"][a] for a,z in choices)
        gain+=level*unit(r["W"])
    if mode!="static" and risk:
        raise AssertionError("outside certificate")
    return dict(mode=mode,n=len(rows),bits=COST[mode]*len(rows),
                request_mW=sum(unit(r["W"])*STEPS for r in rows),
                served_mW=gain,unproved=risk,refused=refused,changes=switched,
                trigger=triggered,full=full,background=sum(not r["pre_cert"] for r in rows),
                base_bad=sum(not r["pre_ok"] for r in rows),
                exact_bad=sum(not r["static_ok"] for r in rows) if mode=="static" else 0)


def frontier(groups):
    # Each group is assigned one of the four update decoders before the
    # realization is known. Optimize total guaranteed mW at each exact bit cost.
    dp=np.array([0],dtype=np.int64)
    back=[]
    for menu in groups:
        nxt=np.full(len(dp)+max(m["bits"] for m in menu),-1,dtype=np.int64)
        prev=np.full(len(nxt),-1,dtype=np.int8)
        for j,m in enumerate(menu):
            off=m["bits"]
            view=nxt[off:off+len(dp)]
            trial=dp+m["served_mW"]
            use=(dp>=0)&(trial>view)
            view[use]=trial[use]
            prev[off:off+len(dp)][use]=j
        dp=nxt
        back.append(prev)
    chosen=np.flatnonzero(dp>np.r_[-1,np.maximum.accumulate(dp)[:-1]])
    for b in chosen:
        k=int(b)
        ids=[]
        for menu,prev in zip(groups[::-1],back[::-1]):
            j=int(prev[k])
            assert j>=0
            ids.append(j)
            k-=menu[j]["bits"]
        ids.reverse()
        assert k==0 and sum(m[j]["served_mW"] for j,m in zip(ids,groups))==dp[b]
        yield int(b),int(dp[b]),ids


def main():
    groups=defaultdict(list)
    for r in json.loads((OUT/"menus.json").read_bytes()):
        key=tuple(r[k] for k in ("kind","net","style","group"))
        groups[key].append(r)
    plans,results,curve,allocation=[],[],[],[]
    for kind in ("mixed","drift"):
        choices=[]
        names=[]
        for key,rows in groups.items():
            if key[0]!=kind:
                continue
            info=dict(zip(("kind","net","style","group"),key))
            slate=[]
            for mode in OPTIONS:
                plan=decoder(rows,mode)
                rec=score(rows,mode,plan)
                results.append(dict(**info,**rec))
                plans.append(dict(**info,mode=mode,mapping=[[a,k,b,z] for (a,k),(b,z) in plan.items()]))
                if mode in OPTIONS[3:]:
                    slate.append(rec)
            choices.append(slate)
            names.append(list(key))
        N=sum(m[0]["n"] for m in choices)
        total=sum(m[0]["request_mW"] for m in choices)
        for b,z,ids in frontier(choices):
            used=[m[j] for m,j in zip(choices,ids)]
            curve.append(dict(kind=kind,bits=b,bits_per_request=b/N,served_mW=z,capacity=z/total,
                     metered=sum(r["n"] for r in used if r["bits"])/N,
                     changed=sum(r["changes"] for r in used),refused=sum(r["refused"] for r in used)))
            allocation.append(dict(kind=kind,bits=b,ids="".join(map(str,ids))))
        save(kind+"_order",names)
    frame=pd.DataFrame(results)
    frame.to_csv(OUT/"groups.csv",index=False)
    totals=frame.groupby(["kind","mode"],sort=False)[list(results[0].keys())[5:]].sum().reset_index()
    totals["capacity"]=totals.served_mW/totals.request_mW
    totals.to_csv(OUT/"comparison.csv",index=False)
    pd.DataFrame(curve).to_csv(OUT/"frontier.csv",index=False)
    save("decoders",plans)
    save("allocations",allocation)
    print(totals[["kind","mode","n","capacity","unproved","exact_bad","refused","changes"]].to_string(index=False))


if __name__=="__main__":
    main()
