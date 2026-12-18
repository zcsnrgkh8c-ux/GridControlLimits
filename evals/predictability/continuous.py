"""Continuous L1 future balls. Independent of the retrospective transition library."""
import numpy as np
from evals.robust_information.tube import floor_abs
from .data import model, Tube, E, EPS, get, table, networks, decide
from .study import targets
from .outcomes import BOTH, SAFE, FAIL, NAMES, actions


def root_bound(A,B,m):
    """Small stable root of u(m-u) >= A+B u, inflated and checked."""
    w = m-B
    disc = w*w-4*A
    u = 2*A/np.maximum(1.e-12,w+np.sqrt(np.maximum(0.,disc)))+1.e-7
    valid = (w>0)&(disc>0)&(u<m)&(u*(m-u)>A+B*u)
    return np.where(valid,u,np.inf)


def bound(f,left,right,peak,D):
    # On a chord of AC solutions, the mismatch is bounded by the endpoint
    # residuals plus 1/4 |delta V| |delta I|. D is in VA, not per unit.
    vlow = floor_abs(left.v,right.v)
    vhigh = np.maximum(abs(left.v),abs(right.v))
    m = vlow[:,f.cols].min(1)
    b = np.maximum(abs(left.i),abs(right.i))
    d = np.maximum(left.residual,right.residual)+1.e-8
    d += .25*abs((left.v[:,f.cols]-right.v[:,f.cols])*(left.i-right.i))
    z = f.zh
    zmax = z.max()
    A = (d@z.T).max(1)+D*zmax
    B = (b@z.T).max(1)
    u = root_bound(A,B,m)
    global_q = ((peak@f.za.T).max(1)+D*zmax)/(.8*E)**2
    ok = (vlow.min(1)-u>.8*E)&(global_q<1)
    r = np.where(ok,u,0.)
    den = np.maximum(1.,m-r)
    di = (f.root(d+b*r[:,None])+D)/den[:,None]+1.e-7
    l,h = f.root(left.i),f.root(right.i)
    top = np.maximum(abs(l),abs(h))
    safe = ok & (vlow.min(1)-r>.9*E)&(vhigh.max(1)+r<1.1*E)&(top+di<f.rating).all(1)
    bad = ok & ((vhigh.min(1)+r<.9*E)|(vlow.max(1)-r>1.1*E)|
                (floor_abs(l,h)-di>f.rating).any(1))
    return safe,bad,np.where(ok,r,np.inf)


def outer(f,s,p,D):
    start = f.point(s)
    base,broken,rad = bound(f,start,start,abs(s),D)
    center = abs(start.v.reshape(len(s),-1,3)[:,p["site"]])/E
    possible = np.ones((len(s),2),bool)
    for i in np.flatnonzero(np.isfinite(rad)):
        possible[i] = False
        possible[i,list(actions(center[i],p,EPS+rad[i]/E))] = True
    all_safe, all_fail = base.copy(), np.ones(len(s),bool)
    for a in (0,1):
        j = f.index(p["node"],a)
        peak = abs(s)
        peak[:,j] += p["power"]
        left,good = start,base.copy()
        for k in range(1,9):
            right = f.injection(s,j,p["power"]*k/8)
            good &= bound(f,left,right,peak,D)[0]
            left = right
        fail = bound(f,right,right,peak,D)[1]
        all_safe &= ~possible[:,a]|good
        all_fail &= ~possible[:,a]|fail
    if (all_safe & (all_fail|broken)).any():
        raise ArithmeticError("disjoint certificates")
    return np.where(all_safe,SAFE,np.where(all_fail|broken,FAIL,0))


def candidates(f,z,p):
    """Use only a verified violation on the way to the full request."""
    point = f.point(z)
    y = abs(point.v.reshape(len(z),-1,3)[:,p["site"]])/E
    zero = np.zeros_like(z.real)
    pre,_,dv,_ = f.enclose(point,point,zero)
    delta = dv.reshape(len(z),-1,3)[:,p["site"]].max(1)/E
    chosen = np.array([decide(u,p) for u in y])
    passed = np.zeros(len(z),bool)
    for phase in (0,1):
        pick = np.flatnonzero(pre & (delta<EPS) & (chosen==phase))
        if not len(pick):
            continue
        end = f.injection(z[pick],f.index(p["node"],phase),p["power"])
        passed[pick] = f.enclose(end,end,zero[pick])[1]
    return passed


def witnesses(f,s,p,D,h,local):
    # Concentrate a real increment at a physically loaded phase with high
    # transfer impedance to the request. Only verified failures count.
    design = f.demand()[:p["through"]]
    can = np.flatnonzero(abs(design).max(0)>0)
    results = np.full((len(s),3),-1,dtype=int)
    used = np.zeros_like(results,dtype=float)
    for a in (0,1,2):
        allowed = can[can%3==a]
        if not len(allowed):
            continue
        cap = np.full(len(design[0]),min(.10*p["kva"]*1000,D))
        if local:
            cap = np.minimum(cap, h*abs(np.diff(design.real,axis=0)).max(0))
        j = int(allowed[(f.za[f.index(p["node"],a),allowed]*cap[allowed]).argmax()])
        if cap[j]<=0:
            continue
        for mult in (1.,.5,.25,.125,.0625):
            z = s.copy()
            inc = cap[j]*mult
            z[:,j] += inc
            try:
                valid = candidates(f,z,p)
            except ArithmeticError:
                continue
            results[valid,a] = j
            used[valid,a] = inc
            break
        else:
            raise ArithmeticError("uncertified witness search")
    return results,used


def main():
    records, bounds = [], []
    for n in networks():
        f = Tube(model(n))
        t,_,_ = targets(n.label)
        s = f.demand()[t]
        for p in [r for r in get("plans") if r["name"]==n.label]:
            retained = [dict(),dict()]
            for scale in (0.,.01,.1,.5):
                state = outer(f,s,p,p["speeds"]["p90"]*n.kva*1000*scale)
                bounds.append(dict(net=n.label,style=p["style"],scale=scale,n=len(t),
                                   safe=int((state==SAFE).sum()),fail=int((state==FAIL).sum())))
            for h in (1,3):
                D = p["speeds"]["p90"]*n.kva*1000*h
                state = outer(f,s,p,D)
                bounds.append(dict(net=n.label,style=p["style"],scale=h,n=len(t),
                                   safe=int((state==SAFE).sum()),fail=int((state==FAIL).sum())))
                actual = np.array(p["actual"],bool)
                for local in (1,0):
                    found,used = witnesses(f,s,p,D,h,local)
                    for i,j in enumerate(t):
                        if actual[j] and (found[i]>=0).any():
                            k = int(found[i].max())
                            retained[local].setdefault(i,(k,used[i,k%3]))
                    if not local:
                        retained[0].update(retained[1])
                    for i,j in enumerate(t):
                        k,inc = retained[local].get(i,(-1,0.))
                        if k>=0 and state[i]!=0:
                            raise ArithmeticError("continuous contradiction")
                        records.append(dict(net=n.label, style=p["style"], h=h, hour=int(j+1),
                            VA=D, proof=("unresolved" if state[i]==0 else NAMES[state[i]]),
                            local=local, constructive=int(k>=0), inc_W=inc,
                            bus=n.buses[f.c.active[k//3]] if k>=0 else "", phase=k%3 if k>=0 else -1))
        print(n.label,flush=True)
    table("continuous", records)
    table("outer",bounds)


if __name__=="__main__":
    main()
