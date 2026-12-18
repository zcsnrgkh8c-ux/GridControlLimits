"""Equal-size local predictors for constraint labels, latent targets and signed margins."""
from __future__ import annotations

import numpy as np
from evals.phase_jepa import model as old

KINDS = ("single","single_jepa","heads","heads_jepa","direct","residual")
CONSTRAINTS = ("undervoltage","overvoltage","line_thermal","unbalance")
UNITS = np.array([.02,.02,30.,2.])
REGRESSORS = ("direct","residual")
LAT = 4


def satisfies(m):
    """Strict limits for line loading and unbalance. Voltage limits are inclusive."""
    ok = m >= 0
    ok[...,2:] = m[...,2:] > 0
    return ok


def initialize(dim,rng):
    # Use the same random stream as the single-logit control, including the sampler.
    w = old.initialize(dim,rng)
    w["e"] = w["e"][:1].reshape(4,LAT).copy()*2
    w["eb"] = np.zeros_like(w["e"])
    w["d"] = w["d"].reshape(4,LAT).copy()*2
    w["db"] = np.zeros(4)
    return w


def encode(w,m):
    # Scalar encoder per constraint, no channel may see another target.
    return np.tanh(m[:,:,None]*w["e"]+w["eb"])


def forward(w,h,x,kind):
    z = encode(w,h)
    joint = np.concatenate((z.reshape(len(x),-1),x),axis=1)
    mid = np.tanh(joint @ w["c"] + w["cb"])
    pred = np.tanh(mid @ w["p"] + w["pb"]).reshape(-1,4,LAT)
    out = (pred*w["d"]).sum(axis=2)+w["db"]
    if kind=="residual":
        out += np.sinh(h)
    return out,(z,joint,mid,pred)


def objective(out,truth,kind):
    if kind in REGRESSORS:
        diff = out - np.sinh(truth)
        return np.mean(diff**2), 2*diff/diff.size
    y = satisfies(truth).astype(float)
    ce = (np.logaddexp(0.,out) - out*y).mean()
    grad = (1/(1+np.exp(-np.clip(out,-50,50))) - y)/y.size
    # Paired ranking terms stay within a packet, power and constraint.
    label = y.reshape(-1,3,4)
    score = out.reshape(-1,3,4)
    pairs = label[:,:,None,:]*(1-label[:,None,:,:])
    pairs /= max(1.,pairs.sum())
    diff = score[:,None,:,:]-score[:,:,None,:]
    rank = (pairs*np.logaddexp(0.,diff)).sum()
    d = .5*pairs/(1+np.exp(-np.clip(diff,-50,50)))
    grad += (d.sum(axis=1)-d.sum(axis=2)).reshape(-1,4)
    return ce+.5*rank,grad


def loss_grad(w,teacher,h,x,truth,kind):
    if kind not in KINDS[2:]:
        raise ValueError(kind)
    out,(z,joint,mid,pred) = forward(w,h,x,kind)
    loss,ds = objective(out,truth,kind)
    g = {"d":(pred*ds[:,:,None]).sum(axis=0),"db":ds.sum(axis=0)}
    dp = ds[:,:,None]*w["d"]
    alignment = 0.
    if kind=="heads_jepa":
        target = encode(teacher,truth)
        delta = pred-target
        alignment = np.mean(delta**2)
        dp += 2*old.ALIGN*delta/delta.size
    dp = (dp*(1-pred**2)).reshape(len(h),-1)
    g["p"],g["pb"] = mid.T @ dp,dp.sum(axis=0)
    dm = (dp @ w["p"].T)*(1-mid**2)
    g["c"],g["cb"] = joint.T @ dm,dm.sum(axis=0)
    dz = (dm @ w["c"][:4*LAT].T).reshape(z.shape)
    centered = z-z.mean(axis=0)
    sd = np.sqrt(np.mean(centered**2,axis=0)+1e-6)
    shortage = np.maximum(.25-sd,0)
    dz -= .5*centered*(shortage/sd)/z.size
    de = dz*(1-z**2)
    g["e"],g["eb"] = (de*h[:,:,None]).sum(axis=0),de.sum(axis=0)
    total = loss + old.ALIGN*alignment + .25*np.mean(shortage**2)
    return float(total),g,dict(task=float(loss),alignment=float(alignment),std=float(sd.mean()))


def fit(data,seed,kind,steps=old.STEPS):
    if kind in KINDS[:2]:
        return old.fit(data,seed,old.ALIGN if kind=="single_jepa" else 0.,steps=steps)
    rng = np.random.default_rng(seed)
    w = initialize(data.x.shape[-1],rng)
    teacher = {k:w[k].copy() for k in ("e","eb")}
    m = {k:np.zeros_like(a) for k,a in w.items()}
    v = {k:np.zeros_like(a) for k,a in w.items()}
    log = []
    for t in range(1,steps+1):
        idx = np.concatenate([rng.choice(g,len(range(j,old.BATCH,len(data.groups))))
                              for j,g in enumerate(data.groups)])
        loss,g,diag = loss_grad(w,teacher,data.now[idx].reshape(-1,4),
                data.x[idx].reshape(old.BATCH*3,-1),data.target[idx].reshape(-1,4),kind)
        if not np.isfinite(loss):
            raise ArithmeticError("Divergent training")
        lr = old.LR*(.3+.7*(1+np.cos(np.pi*t/steps))/2)
        for k in w:
            m[k] = .9*m[k]+.1*g[k]
            v[k] = .999*v[k]+.001*g[k]**2
            w[k] -= lr*(m[k]/(1-.9**t)/(np.sqrt(v[k]/(1-.999**t))+1e-8)+1e-4*w[k])
        for k in teacher:
            teacher[k] = old.EMA*teacher[k]+(1-old.EMA)*w[k]
        if t==1 or t%200==0 or t==steps:
            log.append(dict(step=t,loss=loss,**diag))
    return w,dict(history=log)


def predict(w,inp,kind):
    """Only pre-action inputs. Regression outputs are in normalized physical units."""
    if kind in KINDS[:2]:
        return old.predict(w,inp)[...,None]
    x = np.clip((inp.x-w["mean"])/w["sd"],-5,5)
    raw,_ = forward(w,inp.current.reshape(-1,4),x.reshape(-1,x.shape[-1]),kind)
    return raw.reshape(*x.shape[:-1],4)
