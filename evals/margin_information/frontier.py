"""Exact minimum sensors on the finite, two-command, one-watt experiment."""
from functools import lru_cache
import numpy as np

ERRORS={"v":[0.,.0001,.0005,.001,.002,.005],"i":[1.,5.]}


def first_failure(lo,hi):
    # If a bisection bracket crosses an integer watt, we need another flow.
    if not np.array_equal(np.floor(lo*1000),np.floor(hi*1000)):
        raise ValueError("Watt boundary requires refinement")
    return np.floor(lo*1000).astype(int)+1


def conflicts(fail):
    """Opposite singleton decisions. At fail_W the physical task already fails."""
    end=int(fail.max(1).min())
    only_a=np.flatnonzero(fail[:,1]<end)
    only_b=np.flatnonzero(fail[:,0]<end)
    a,b=np.repeat(only_a,len(only_b)),np.tile(only_b,len(only_a))
    when=np.maximum(fail[a,1],fail[b,0])
    order=np.argsort(when,kind="stable")
    return end,a[order],b[order],when[order]


def mask(row):
    return int.from_bytes(np.packbits(row,bitorder="little").tobytes(),"little")


def hit(rows):
    """Minimum hitting set on bit-mask constraints, with dominance and memoization."""
    if 0 in rows:
        return None
    @lru_cache(None)
    def best(rem):
        if not rem:
            return ()
        common=rem[0]
        for req in rem[1:]:
            common&=req
        if common:
            return ((common&-common).bit_length()-1,)
        opts={}
        first=min(rem,key=int.bit_count)
        while first:
            bit=first&-first
            first-=bit
            rest=tuple(r for r in rem if not bit&r)
            opts.setdefault(rest,bit.bit_length()-1)
        return min(((j,)+best(rest) for rest,j in opts.items()),
                   key=lambda x:(len(x),x))
    return sorted(best(tuple(rows)))


def trace(fail,y,err):
    """Re-solve only when the incumbent loses feasibility."""
    end,a,b,when=conflicts(fail)
    regimes=[dict(start=0,cost=0,sites=[],pair=None)]
    if not len(a):
        return regimes
    diff=abs(y[a]-y[b]).max(2)
    by_pair=diff>2*err
    rows=[]
    current=0
    j=0
    while j<len(when):
        p=int(when[j])
        lost=None
        while j<len(when) and when[j]==p:
            item=mask(by_pair[j])
            if not current&item and lost is None:
                lost=j
            if not any(r&item==r for r in rows):
                rows=[r for r in rows if r&item!=item]+[item]
            j+=1
        if lost is None:
            continue
        chosen=hit(rows)
        if chosen is None:
            lost=next(ix for ix in range(j) if not by_pair[ix].any())
            current=0
        else:
            current=sum(1<<site for site in chosen)
        regimes.append(dict(start=p,cost=None if chosen is None else len(chosen),sites=chosen,
                            pair=[int(a[lost])+1,int(b[lost])+1],
                            full_gap=float(diff[lost].max()/2)))
        if chosen is None:
            break
    # Each design must cover every incompatible pair through its last watt.
    for k,seg in enumerate(regimes):
        last=regimes[k+1]["start"]-1 if k+1<len(regimes) else end-1
        idx=when<=last
        if seg["cost"] is not None and not by_pair[idx][:,seg["sites"]].any(1).all():
            raise ArithmeticError("Bad placement")
    return regimes


def cost_at(regimes,p):
    return next(s["cost"] for s in reversed(regimes) if p>=s["start"])


def coalesce(regimes):
    result=[]
    for r in regimes:
        if not result or result[-1][1]!=r["cost"]:
            result.append([r["start"],r["cost"]])
    return result


def analyze(fail,v,i):
    end,a,b,when=conflicts(fail)
    levels=[]
    for key,y in (("v",v),("i",i)):
        if len(a):
            g=abs(y[a]-y[b]).max(2)*.5
            single,all_sites=float(g.min(0).max()),float(g.max(1).min())
        else:
            single=all_sites=None
        for err in ERRORS[key]:
            tr=trace(fail,y,err)
            levels.append(dict(sensor=key,err=err,one=single,all=all_sites,
                               cost=tr[-1]["cost"],steps=coalesce(tr),designs=tr))
    return dict(end=end,zero=int(fail.min(0).max()),pairs=len(a),levels=levels)
