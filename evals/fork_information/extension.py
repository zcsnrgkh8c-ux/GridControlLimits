"""Secondary diagnostics. Finite comparison lower bounds and an independent DistFlow root check."""
import json
from itertools import combinations
import numpy as np
from .network import OUT,E,K,RS,RN,ERR,POINTS,loads,flow,safe,apply,crossing
from .certificates import min_bits,thresholds,regions,check_code


def depth_two(y,err,allowed):
    """Find an adaptive tree of depth <= 2 for a fixed analog sample."""
    choices=list(thresholds(y,err))
    def leaf(h):
        ok=np.flatnonzero(allowed[h].all(0))
        return int(ok[0]) if ok.size else None
    for first in choices:
        children={}
        for (bit,),h in regions(y,err,[first]):
            direct=leaf(h)
            if direct is not None:
                children[bit]=dict(action=direct)
                continue
            for second in choices:
                leaves={b:leaf(hh) for (a,b),hh in regions(y,err,[first,second]) if a==bit}
                if leaves and None not in leaves.values():
                    children[bit]=dict(test=second,actions=leaves)
                    break
            if bit not in children:
                break
        else:
            return dict(test=first,children=children)
    return None


def independent():
    results=[]
    p=loads("independent")
    for r in POINTS:
        allowed=safe(*flow(apply(p,12000),r))
        assert np.array_equal(allowed,np.repeat(~np.eye(3,dtype=bool),3,axis=0))
        for name,obs in zip("FLN",np.moveaxis(abs(flow(p,r)[0])/E,1,0),strict=True):
            # Round off phase-rotation noise. Verify again on both sides of nominal uncertainty.
            y=np.round(obs,12)
            count,tests=min_bits(allowed,y,ERR)
            for eps in (ERR-1e-7, ERR+1e-7):
                assert min_bits(allowed,obs,eps)[0]==count
            options=list(thresholds(y,ERR))
            exhaustive=[]
            for n in range(3):
                num=sum(check_code(allowed,y,ERR,t) for t in combinations(options,n))
                exhaustive.append(num)
                if num:
                    break
            if count is not None:
                assert check_code(allowed,obs,ERR,tests)
            if count==3:
                assert exhaustive==[0,0,0]
            tree=depth_two(y,ERR,allowed) if count==3 else None
            results.append(dict(r=r,bus=name,candidates=len(options),passing=exhaustive,
                                fixed=count,code=tests,adaptive=tree))
    return results


def scalar(P,Q,r):
    """P and Q denote active demands on L and N. Reactive load is zero."""
    b=1+K*K
    def ell(x,t,w):
        a=w-2*t*x
        return 2*x*x/(a+np.sqrt(a*a-4*b*t*t*x*x))
    lo,hi=50600.,E**2
    for _ in range(52):
        w=(lo+hi)/2
        T=r*ell(P,r,w)+RN*ell(Q,RN,w)
        f=w+2*RS*(P+Q+b*T)+b*RS**2*((P+Q+T)**2+(K*T)**2)/w
        if f<E**2:
            lo=w
        else:
            hi=w
    return np.sqrt(w-2*r*P-b*r*r*ell(P,r,w))


def branch_gap(r):
    return (scalar(11500,2300,r)-scalar(2300,25300,r))/E


def main():
    proofs=[]
    for t in (2*ERR,0.,-2*ERR):
        a=crossing(t)
        lo,hi=a-1e-9,a+1e-9
        assert branch_gap(lo)>t>branch_gap(hi)
        proofs.append([lo,hi,branch_gap(lo)-t,branch_gap(hi)-t])
    extra=independent()
    print([(v["r"],v["bus"],v["fixed"],v["adaptive"] is not None) for v in extra])
    print(extra[3])
    (OUT/"diagnostics.json").write_text(json.dumps(dict(brackets=proofs,decision_trees=extra),indent=2))


if __name__=="__main__":
    main()
