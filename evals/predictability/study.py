"""Exact finite-library thresholds and a separate early-only transfer diagnostic."""
import numpy as np
from .data import OUT, get, table, EPS, RAD, hours
from .outcomes import SAFE, FAIL, BOTH, EMPTY, NAMES, outcome

KS = (0,1,2,4)
LS = (1,2,4)
ES = (0.,.0005,EPS,.002)
HS = (1,3)


def targets(name):
    cut, wins = hours(name)
    origins = np.concatenate([np.arange(a+3,b-3) for a,b in wins])
    prior = np.concatenate([np.arange(a+3,min(a+24,cut)) for a in range(0,cut,24)])
    return origins, prior, cut


def observed(x,p):
    i = int(p["name"].split("_T")[1])
    noise = np.random.default_rng([2026121809,i,1]).uniform(-1.,1.,x.shape)
    return x+RAD*noise


def features(x,p):
    return np.column_stack([x[:,p["site"],:3]/RAD[:3]]+
        [x[:,j,3:]/RAD[3:] for j in p["sites"]])


def histories(obs, library, t, ref, k, L):
    # t and ref each start at least three hours after the block boundary.
    if k not in KS or L not in LS or min(t.min(),ref.min()) < L-1:
        raise ValueError("history")
    return np.logical_and.reduce([
        (abs(obs[t-j,None,:3+4*k]-library[None,ref-j,:3+4*k])<=1).all(2)
        for j in range(L)])


def distance(x,y):
    return abs(x[:,None]-y[None]).sum(2)


def nearest(dist, codes):
    return np.stack([dist[:,(codes & label)>0].min(1,initial=np.inf)
                     for label in (SAFE, FAIL)],axis=1)


def thresholds(matches, critical):
    return np.where(matches[:,:,None],critical[None,:,:],np.inf).min(1)


def classify(critical, radius):
    if radius<0 or not np.isfinite(radius):
        raise ValueError("radius")
    return (critical[:,0]<=radius).astype(int)+2*(critical[:,1]<=radius)


def count(pred,actual):
    return dict(n=len(pred),safe=int(sum(pred==SAFE)),fail=int(sum(pred==FAIL)),
                mixed=int(sum(pred==BOTH)),empty=int(sum(pred==EMPTY)),
                false_safe=int(sum((pred==SAFE)&~actual)),false_fail=int(sum((pred==FAIL)&actual)),
                actual_fail=int(sum(~actual)))


def limits(x,p,eps):
    return np.array([outcome(y,p,ok,eps) for y,ok in
                     zip(x[:,p["site"],:3],p["feasible"],strict=True)])


def finite(p,x,norm):
    t, ref, cut = targets(p["name"])
    base = dict(net=p["name"],style=p["style"])
    lib = features(x,p)
    obs = features(observed(x,p),p)
    actual = np.array(p["actual"],bool)
    # Retrospective dictionary is deliberately separate from the early predictor.
    states = np.arange(cut,len(x))
    dist = distance(norm[t],norm[states])
    d0 = distance(norm[ref],norm[:cut])
    seen = {(k,L):histories(obs,lib,t,t,k,L) for k in KS for L in LS}
    prior = {(k,L):histories(obs[:t[-1]+1],lib[:cut],t,ref,k,L) for k in KS for L in LS}
    assert all(q.diagonal().all() for q in seen.values())
    records, detail, transfer, crit, future = [], [], [], [], []
    for eps in ES:
        codes = limits(x,p,eps)
        exact = nearest(dist,codes[states])
        assert (exact.min(1)==0).all()
        if eps==EPS:
            assert ((codes & np.where(actual,SAFE,FAIL))>0).all()
            early = nearest(d0,codes[:cut])
            for j in states:
                future.append(dict(**base,hour=int(j+1),status=NAMES[codes[j]],actual=int(actual[j]),
                                   safe_A=p["feasible"][j][0],safe_B=p["feasible"][j][1]))
        for (k,L), matches in seen.items():
            limits_now = thresholds(matches,exact)
            assert (limits_now<=exact).all()
            common = dict(**base,k=k,L=L,eps=eps)
            if eps==EPS:
                blind = thresholds(prior[k,L],early)
                for i,j in enumerate(t):
                    crit.append(dict(**common,hour=j+1,candidates=int(matches[i].sum()),
                        reach_safe=limits_now[i,0],reach_fail=limits_now[i,1],
                        full_safe=exact[i,0],full_fail=exact[i,1]))
            for h in HS:
                truth = actual[t+h]
                jump = abs(norm[t+h]-norm[t]).sum(1)
                if eps==EPS:
                    r = h*p["speeds"]["p90"]
                    pred = classify(blind,r)
                    transfer.append(dict(**common,h=h,**count(pred,truth)))
                for speed,v in p["speeds"].items():
                    for shock in (0.,.01):
                        radius = h*v+shock
                        full = classify(exact,radius)
                        pred = classify(limits_now,radius)
                        inside = jump<=radius
                        assert not (pred==EMPTY).any() and not ((full==BOTH)&(pred!=BOTH)).any()
                        row = dict(**common,h=h,speed=speed,shock=shock,radius=radius,
                            n=len(t), safe=int(sum(pred==SAFE)),fail=int(sum(pred==FAIL)),mixed=int(sum(pred==BOTH)),
                            full_mixed=int(sum(full==BOTH)),at_rest=int(sum(codes[t]==BOTH)),
                            outside=int(sum(~inside)))
                        records.append(row)
                        if eps!=EPS:
                            continue
                        wrong = ((pred==SAFE)&~truth)|((pred==FAIL)&truth)
                        assert not (inside & wrong).any()
                        if speed=="p90" and shock==0. and (k,L) in ((0,1),(1,2),(4,4)):
                            for i,j in enumerate(t):
                                detail.append(dict(**common,h=h,hour=int(j+1),target=int(j+1+h),
                                    actual=int(truth[i]),delta=jump[i],budget=radius,in_budget=int(inside[i]),
                                    status=NAMES[pred[i]],full=NAMES[full[i]],future_meter=NAMES[codes[j+h]],
                                    blind=NAMES[blind_status(blind[i],radius)]))
    return records,detail,transfer,crit,future


def blind_status(row,r):
    return int(row[0]<=r)+2*int(row[1]<=r)


def main():
    cache = np.load(OUT/"data.npz")
    results = [[] for _ in range(5)]
    for p in get("plans"):
        name = p["name"]
        for bucket, rows in zip(results,finite(p,cache[name],cache[name+"_s"]),strict=True):
            bucket.extend(rows)
    for key,rows in zip(("grid","detail","blind","critical","meter"),results):
        table(key,rows)
        print(key,len(rows))


if __name__=="__main__":
    main()
