"""Rebuild the capacity tables or summarize previously computed brackets."""
import csv
import json
import sys
from itertools import combinations
import numpy as np
from .feeders import OUT
from .capacity import model, networks, solve_case, sites, add
from .frontier import analyze, conflicts, first_failure, cost_at

STYLES=("remote","spread","head")
REASONS=("low","high","thermal")


def refine(c,net,d):
    # Re-solve any exact integer watt straddled by a numerical bracket.
    lo,hi=d["lo"].copy(),d["hi"].copy()
    if np.max(hi-lo)>.00002:
        raise ArithmeticError("Capacity error")
    for t,a in np.argwhere(np.floor(lo*1000)!=np.floor(hi*1000)):
        p=np.floor(hi[t,a]*1000)/1000
        r=c.reserve(add(net,d["ids"],a,p,[t])).min()
        if abs(r)<1.e-10:
            raise ArithmeticError("Grazing an integer watt")
        if r>0:
            lo[t,a]=p
        else:
            hi[t,a]=np.nextafter(p,-np.inf)
    return first_failure(lo,hi)


def certify(fail,y,record):
    # All candidate sites measured independently. Exhaustive at costs 0, 1 and 2.
    end,a,b,when=conflicts(fail)
    diff=abs(y[a]-y[b]).max(2)
    for step in record["designs"]:
        p=step["start"]
        feasible=fail>p
        assert feasible.any(1).all()
        sel=when<=p
        split=diff[sel]>2*record["err"]
        k=step["cost"]
        if k is None:
            assert (~split.any(1)).any()
            continue
        if k==0:
            assert feasible.all(0).any()
        else:
            assert not feasible.all(0).any() and split[:,step["sites"]].any(1).all()
        if k>=2:
            assert not split.all(0).any()
        if k>=3:
            assert not any((split[:,i]|split[:,j]).all() for i,j in combinations(range(y.shape[1]),2))
    for z,p in zip(record["designs"],[x["start"] for x in record["designs"][1:]]+[end]):
        if z["cost"] is not None:
            assert (diff[when<p][:,z["sites"]]>2*record["err"]).any(1).all()


def csv_file(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as h:
        w=csv.DictWriter(h,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def collect(reuse=False):
    OUT.mkdir(exist_ok=True,parents=True)
    records=[]
    summary=[]
    for net in networks():
        c=model(net)
        v,i=c.solve(net.powers)
        for style in STYLES:
            slug=net.label+"_"+style
            path=OUT/(slug+".npz")
            if reuse:
                with np.load(path) as data:
                    d={k:data[k] for k in ("ids","lo","hi","reason")}
                    if not (np.array_equal(data["v"],v) and np.array_equal(data["i"],i)
                            and np.array_equal(d["ids"],sites(c,net,style))):
                        raise ArithmeticError("Stale cache")
            else:
                d=solve_case(c,net,style)
                np.savez_compressed(path,**d,v=v,i=i)
            fail=refine(c,net,d)
            r=analyze(fail,v,i)
            h=int(fail.max(1).argmin())
            a=int(fail[h].argmax())
            r.update(name=net.label,style=style,n=len(net.buses),customers=net.count,kva=net.kva,
                     hour=h+1,reason=REASONS[d["reason"][h,a]],fail=fail.tolist(),
                     injections=d["ids"].tolist(),buses=net.buses,
                     bracket_max_W=float((d["hi"]-d["lo"]).max()*1000))
            for level in r["levels"]:
                certify(fail,{"v":v,"i":i}[level["sensor"]],level)
                summary.append(dict(feeder=net.label,n=r["n"],kVA=net.kva,style=style,
                                    sensor=level["sensor"],eps=level["err"],first_fail_W=r["end"],
                                    fixed_W=r["zero"]-1,binding=r["reason"],hour=h+1,
                                    cost_at_last_W="blind" if level["cost"] is None else level["cost"],
                                    one_critical=level["one"],all_critical=level["all"],
                                    steps=json.dumps(level["steps"])))
            records.append(r)
    (OUT/"results.json").write_text(json.dumps(records,allow_nan=False,indent=1),encoding="utf8")
    csv_file("frontiers.csv",summary)
    print(len(records),len(summary),max(r["bracket_max_W"] for r in records))


if __name__=="__main__":
    collect("--reuse" in sys.argv)
