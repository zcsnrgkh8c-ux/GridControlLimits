"""Assemble the summary; no iid or confidence interval interpretation."""
import json
import numpy as np
from collections import Counter
from .bounds import OUT,write

def load(name):
    return json.loads((OUT/(name+".json")).read_bytes())


def key(r):
    return tuple(r[k] for k in ("feeder","style","first","mode","eps","rho"))


def aggregate():
    old=load("bounds")
    refined=load("projected")
    history={key(r):r for r in old}
    for r in refined:
        b=history[key(r)]
        for col in ["full","info","loss","eta"]:
            if r[col+"_lo"]<b[col+"_lo"]-1.e-6 or r[col+"_hi"]>b[col+"_hi"]+1.e-6:
                raise ArithmeticError((key(r),col))
    history.update({key(r):r for r in refined})
    tr=load("transfer")
    main=[]
    for q in tr:
        k=(q["feeder"],q["style"],q["first"],"one",.002,.05)
        r=history[k]
        assert r["eta_hi"]==q["test_hi"] and r["eta_lo"]==q["test_lo"]
        main.append({**r,**q,"new_rule_proven":q["frozen"]=="fails" and q["frozen_W"]<r["info_lo"]})
    write("primary.csv",main)
    (OUT/"primary.json").write_text(json.dumps(main,ensure_ascii=False,allow_nan=False))
    test=[r for r in history.values() if r["window"]=="test"]
    stats=[]
    for rho,err,mode in sorted({(r["rho"],r["eps"],r["mode"]) for r in test}):
        g=[r for r in test if (r["rho"],r["eps"],r["mode"])==(rho,err,mode)]
        assert len(g)==60
        pos=sum(r["eta_lo"]>0 for r in g)
        zero=sum(r["eta_hi"]==0 for r in g)
        widths=np.array([100*(r["eta_hi"]-r["eta_lo"]) for r in g])
        stats.append(dict(rho=rho,eps=err,mode=mode,positive=pos,zero=zero,unresolved=60-pos-zero,
                          median_pp=float(np.median(widths)),mean_pp=float(widths.mean()),
                          worst_pp=float(widths.max()),mean_lo=float(np.mean([r["eta_lo"] for r in g])),
                          mean_hi=float(np.mean([r["eta_hi"] for r in g]))))
    write("summary.csv",stats)
    baseline=[r for r in old if r["rho"]==.05 and r["eps"]==.002 and r["mode"]=="one" and r["window"]=="test"]
    print("Refined mean / median width in percentage points")
    for g in [baseline,main]:
        a=[100*(r["eta_hi"]-r["eta_lo"]) for r in g]
        print(np.mean(a),np.median(a))
    print("Frozen rule repairs",sum(q["new_rule_proven"] for q in main))
    print(Counter(q["transfer"] for q in main))
    print(Counter(q["frozen"] for q in main))
    print("New window higher loss than nominal at fixed site, eps 2‰",sum(
        r["eta_lo"]>history[(*key(r)[:-1],0.)]["eta_hi"] for r in main))
    return main

if __name__=="__main__":
    aggregate()
