"""Conflict-set covering for a finite collection of closed observation boxes."""
from functools import lru_cache
from itertools import combinations
import numpy as np
from evals.fork_information.certificates import witnesses


def cover(masks,n):
    """Minimum unit-cost cover. Return None with the first uncovered witness if impossible."""
    unique={}
    for k,mask in enumerate(masks):
        if mask:
            unique.setdefault(mask,k)
    positions=[[] for _ in range(n)]
    for m,k in unique.items():
        for j in range(n):
            if (m>>j)&1:
                positions[j].append(k)
    for j,opts in enumerate(positions):
        if not opts:
            return None,j
    @lru_cache(None)
    def solve(uncovered):
        if not uncovered:
            return ()
        j=min((i for i in range(n) if uncovered>>i & 1),key=lambda i:len(positions[i]))
        reductions={}
        for k in positions[j]:
            rest=uncovered & ~masks[k]
            if rest==0:
                return (k,)
            reductions.setdefault(rest,k)
        options=[]
        for rest,k in reductions.items():
            if any((other & rest)==other for other in reductions if other!=rest):
                continue
            options.append((k,)+solve(rest))
        return min(options,key=lambda t:(len(t),t))
    return sorted(solve((1<<n)-1)),None


def as_mask(separated):
    return sum(1<<int(i) for i in np.flatnonzero(separated))


def distances(bad,y,radius):
    """Half of the guaranteed separation between the extreme intervals."""
    u=y+radius
    l=y-radius
    return np.stack([(l[s].max(0)-u[s].min(0))/2 for s in bad])


def count(plan):
    return None if plan is None else len(plan)


def threshold_cover(y,radius,eps,bad,coords):
    if not bad:
        return []
    lo=y-radius-eps
    hi=y+radius+eps
    tests=[]; masks=[]
    for j in coords:
        left=np.array([hi[s,j].min() for s in bad])
        right=np.array([lo[s,j].max() for s in bad])
        points=np.unique(np.r_[left,right])
        for cut in (points[:-1]+points[1:])/2:
            mask=as_mask((left<cut)&(cut<=right))
            if mask:
                tests.append([int(j),float(cut)])
                masks.append(mask)
    chosen,_=cover(masks,len(bad))
    return None if chosen is None else [tests[i] for i in chosen]


def decode(y,radius,eps,allowed,tests):
    """Enumerate rectangular cells for all parallel binary messages, same sample."""
    if tests is None:
        return None
    lut={}
    for code in range(1<<len(tests)):
        low=y-radius-eps
        high=y+radius+eps
        for i,(j,cut) in enumerate(tests):
            if (code>>i)&1:
                low[:,j]=np.maximum(low[:,j],cut)
            else:
                high[:,j]=np.minimum(high[:,j],np.nextafter(cut,-np.inf))
        where=np.flatnonzero((low<=high).all(1))
        if where.size:
            actions=np.flatnonzero(allowed[where].all(0))
            if not len(actions):
                raise ValueError("No common action in the decoded box")
            bits="".join(str((code>>i)&1) for i in range(len(tests)))
            lut[bits]=dict(modes=where.tolist(),actions=actions.tolist())
    return lut


def design(y,radius,allowed,eps,full=True):
    if y.ndim!=2 or y.shape!=radius.shape or y.shape[1]%3 or len(y)!=len(allowed):
        raise ValueError("Expected one row per mode and three channels per bus")
    if not np.isfinite(y).all() or not np.isfinite(radius).all() or (radius<0).any() or not np.isfinite(eps) or eps<0:
        raise ValueError("Invalid intervals")
    bad=witnesses(allowed)
    n=y.shape[1]//3
    if not bad:
        return dict(status="universal",sites=[],channels=[],tests=[],on_sites=[],
                    actions=np.flatnonzero(allowed.all(0)).tolist(),conflicts=0)
    if len(bad[0])==1:
        return dict(status="no_action",sites=None,channels=None,tests=None,on_sites=None,
                    conflicts=len(bad),witness=bad[0])
    half=np.maximum(0.,distances(bad,y,radius))
    sites=half.reshape(len(bad),n,3).max(2)
    all_margin=sites.max(1)
    single=sites.min(0)
    data=dict(status="ok",conflicts=len(bad),critical_all=float(all_margin.min()),
              critical_single=single.tolist(),weakest=bad[int(all_margin.argmin())])
    if all_margin.min()<=eps:
        return dict(data,status="indistinguishable",sites=None,channels=None,tests=None,on_sites=None)
    chosen,_=cover([as_mask(v>eps) for v in sites.T],len(bad))
    # Among minimum-cardinality locations, maximize worst-case error tolerance.
    if not full:
        return dict(data,sites=chosen)
    loc=max(combinations(range(n),len(chosen)),key=lambda s:float(sites[:,s].max(1).min()))
    channels,_=cover([as_mask(v>eps) for v in half.T],len(bad))
    tests=threshold_cover(y,radius,eps,bad,range(3*n))
    selected=threshold_cover(y,radius,eps,bad,[3*k+j for k in loc for j in range(3)])
    if tests is None or selected is None:
        raise ArithmeticError("Configuration and threshold feasibility disagree")
    return dict(data,sites=list(loc),channels=channels,tests=tests,on_sites=selected,
                max_tolerance=float(sites[:,loc].max(1).min()),
                decoder=decode(y,radius,eps,allowed,tests),
                selected_decoder=decode(y,radius,eps,allowed,selected))


def bounds(model,eps,full=True):
    """Nominal states are a subset, marginal outer boxes are a superset."""
    y=model["center"]
    nominal=design(y,np.zeros_like(y),model["actual"],eps,full)
    outer=design(y,model["radius"],model["guaranteed"],eps,full)
    intervals={}
    for k in (("sites","channels","tests") if full else ("sites",)):
        lower=count(nominal[k])
        upper=count(outer[k])
        if upper is not None and (lower is None or lower>upper):
            raise ArithmeticError("Inverted configuration bounds")
        intervals[k]=[lower,upper]
    return dict(center=nominal,outer=outer,intervals=intervals)
