"""Finite zero-error decisions under closed, rectangular sensor uncertainty."""
from itertools import combinations, product
import numpy as np


def subsets(n, limit):
    for size in range(1, min(n, limit)+1):
        yield from combinations(range(n), size)


def witnesses(allowed):
    """Only inclusion-minimal incompatible sets are needed."""
    bad = []
    for s in subsets(*allowed.shape):
        if not allowed[list(s)].all(0).any() and not any(t.issubset(s) for t in bad):
            bad.append(frozenset(s))
    return [sorted(s) for s in bad]


def analog(cap, y, error):
    """Certificate for arbitrary use of a noisy vector, continuous prefix capacities."""
    best = np.inf
    certificate = None
    for s in subsets(*cap.shape):
        index = list(s)
        low = (y[index]-error).max(0)
        high = (y[index]+error).min(0)
        if (low <= high).all():
            value = cap[index].min(0).max()
            if value < best:
                best = float(value)
                certificate = dict(states=index, reading=((low+high)/2).tolist())
    return best, certificate


def thresholds(y, error):
    # For x >= t the lower side is open, upper side closed. At an endpoint
    # the law equals that immediately to its left. Midpoints suffice.
    for j in range(y.shape[1]):
        ends = np.unique(np.r_[y[:,j]-error, y[:,j]+error])
        for t in (ends[1:]+ends[:-1])/2:
            yield j, float(t)


def min_bits(allowed, y, error):
    """Exact set cover, counting simultaneous coordinate thresholds, not encoder bits."""
    bad = witnesses(allowed)
    if not bad:
        return 0, []
    choices = {}
    for j,t in thresholds(y,error):
        mask = 0
        for i,s in enumerate(bad):
            v = y[s,j]
            if v.min()+error < t <= v.max()-error:
                mask |= 1 << i
        if mask:
            choices[mask] = (j,t)
    goal = (1 << len(bad))-1
    previous = {0:[]}
    for code, test in choices.items():
        for covered, tests in list(previous.items()):
            both = code | covered
            if both not in previous or len(previous[both]) > len(tests)+1:
                previous[both] = tests+[test]
    return (len(previous[goal]),previous[goal]) if goal in previous else (None,[])


def one_bit(cap,y,error):
    best = float(cap.min(0).max())
    policy = None
    for j,t in thresholds(y,error):
        low = y[:,j]-error < t
        high = y[:,j]+error >= t
        if not low.any() or not high.any():
            continue
        margins = np.stack([cap[mask].min(0) for mask in (low, high)])
        guaranteed = float(margins.max(1).min())
        if guaranteed > best:
            policy = dict(coordinate=j,threshold=t,actions=margins.argmax(1).tolist())
            best = guaranteed
    return best, policy


def regions(y,error,tests):
    """Independent enumeration of feasible messages for a common analog sample."""
    for message in product((0,1),repeat=len(tests)):
        low = y-error
        high = y+error
        for bit,(j,t) in zip(message,tests,strict=True):
            if bit:
                low[:,j] = np.maximum(low[:,j],t)
            else:
                high[:,j] = np.minimum(high[:,j],np.nextafter(t,-np.inf))
        possible = (low<=high).all(1)
        if possible.any():
            yield message, possible


def check_code(allowed,y,error,tests):
    return all(allowed[h].all(0).any() for _,h in regions(y,error,tests))


def brute_analog(cap,y,error):
    """All combos of lower endpoints include a witness for each nonempty intersection."""
    limit = np.inf
    for obs in product(*(np.unique(col-error) for col in y.T)):
        h = ((y-error<=obs)&(y+error>=obs)).all(1)
        if h.any():
            limit = min(limit,cap[h].min(0).max())
    return float(limit)
