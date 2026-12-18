"""Small action-conditioned joint embedding model, with an exact supervised ablation."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

SEEDS = (7,31,79,127,211)
STEPS = 1200
BATCH = 128
LATENT = 16
WIDTH = 48
EMA = .99
ALIGN = 3.0
LR = .002


def initialize(dim, rng):
    w = {}
    for prefix, src, dest in (("e",4,LATENT),("c",dim+LATENT,WIDTH),
                              ("p",WIDTH,LATENT),("d",LATENT,1)):
        w[prefix] = rng.normal(0,(2/(src+dest))**.5,(src,dest))
        w[prefix+"b"] = np.zeros(dest)
    return w


def encode(w, h):
    return np.tanh(h @ w["e"] + w["eb"])


def forward(w, h, x):
    z = encode(w,h)
    joint = np.concatenate((z,x),axis=-1)
    mid = np.tanh(joint @ w["c"] + w["cb"])
    prediction = np.tanh(mid @ w["p"] + w["pb"])
    score = (prediction @ w["d"] + w["db"]).ravel()
    return z, joint, mid, prediction, score


def loss_grad(w, teacher, h, x, future, y, align):
    """Stop gradient at the EMA target. Groups of three rows are actions A/B/C."""
    z, joint, mid, pred, score = forward(w,h,x)
    y = y.reshape(-1,3)
    scores = score.reshape(-1,3)
    ce = (np.logaddexp(0,scores) - y*scores).mean()
    ds = (1/(1+np.exp(-np.clip(scores,-50,50))) - y) / y.size
    # Prefer every feasible action to every infeasible one in the same packet.
    pairs = y[:,:,None]*(1-y[:,None,:])
    pairs /= max(pairs.sum(),1)
    diff = scores[:,None,:] - scores[:,:,None]
    rank = (pairs * np.logaddexp(0,diff)).sum()
    dd = .5*pairs / (1 + np.exp(-np.clip(diff,-50,50)))
    ds = (ds + dd.sum(axis=1) - dd.sum(axis=2)).reshape(-1,1)
    g = {"d":pred.T @ ds,"db":ds.sum(axis=0)}
    dp = ds @ w["d"].T
    error = 0.0
    if align:
        target = encode(teacher,future)
        delta = pred - target
        error = np.mean(delta**2)
        dp += (2*align / delta.size) * delta
    dp *= 1-pred**2
    g["p"],g["pb"] = mid.T @ dp, dp.sum(axis=0)
    dm = (dp @ w["p"].T)*(1-mid**2)
    g["c"],g["cb"] = joint.T @ dm, dm.sum(axis=0)
    dz = dm @ w["c"][:LATENT].T
    # Same variance floor in both networks to discourage constant encodings.
    centered = z - z.mean(axis=0)
    sd = np.sqrt(np.mean(centered**2,axis=0)+1e-6)
    shortage = np.maximum(.25-sd,0)
    dz -= .5 * centered * (shortage/sd) / z.size
    de = dz*(1-z**2)
    g["e"],g["eb"] = h.T @ de, de.sum(axis=0)
    loss = ce + .5*rank + align*error + .25*np.mean(shortage**2)
    return loss,g,dict(loss=float(loss),bce=float(ce),ranking=float(rank),
                       alignment=float(error),context_std=float(sd.mean()))


@dataclass
class Training:
    x: np.ndarray
    now: np.ndarray
    target: np.ndarray
    labels: np.ndarray
    groups: list
    mean: np.ndarray
    sd: np.ndarray


def prepare(train):
    def flatten(a):
        return a.reshape(-1,3,a.shape[-1])
    x = np.concatenate([flatten(b.inp.x) for b in train])
    h = np.concatenate([flatten(b.inp.current) for b in train])
    f = np.concatenate([flatten(b.future) for b in train])
    y = np.concatenate([b.allowed.reshape(-1,3) for b in train]).astype(float)
    names = np.concatenate([np.repeat(b.inp.ident[0],b.allowed.size//3) for b in train])
    groups = [np.flatnonzero(names==s) for s in sorted(set(names))]
    mean,sd = x.mean(axis=(0,1)), x.std(axis=(0,1))
    sd[sd<1e-8] = 1.0
    return Training(np.clip((x-mean)/sd,-5,5),h,f,y,groups,mean,sd)


def fit(data,seed,align,steps=STEPS):
    rng = np.random.default_rng(seed)
    w = initialize(data.x.shape[-1],rng)
    teacher = {k:w[k].copy() for k in ("e","eb")}
    m = {k:np.zeros_like(v) for k,v in w.items()}
    v = {k:np.zeros_like(x) for k,x in w.items()}
    log = []
    for t in range(1,steps+1):
        # Equal sampling probability per training feeder.
        idx = np.concatenate([rng.choice(g,len(range(j,BATCH,len(data.groups))))
                              for j,g in enumerate(data.groups)])
        loss,g,diagnostic = loss_grad(
            w,teacher,data.now[idx].reshape(-1,4),data.x[idx].reshape(BATCH*3,-1),
            data.target[idx].reshape(-1,4) if align else None,data.labels[idx],align)
        if not np.isfinite(loss):
            raise ArithmeticError("Non-finite training objective")
        lr = LR * (.3 + .7*(1+np.cos(np.pi*t/steps))/2)
        for k in w:
            m[k] = .9*m[k] + .1*g[k]
            v[k] = .999*v[k] + .001*g[k]**2
            w[k] -= lr*(m[k]/(1-.9**t)/(np.sqrt(v[k]/(1-.999**t))+1e-8) + 1e-4*w[k])
        for k in teacher:
            teacher[k] = EMA*teacher[k] + (1-EMA)*w[k]
        if t==1 or t%200==0 or t==steps:
            log.append(dict(step=t,**diagnostic))
    # Check representation diversity and alignment vs a shuffled training target.
    h = data.now.reshape(-1,4)
    f = data.target.reshape(-1,4)
    z,_,_,pred,_ = forward(w,h,data.x.reshape(len(h),-1))
    target = encode(teacher,f)
    eig = np.linalg.eigvalsh(np.cov(z.T)).clip(min=0)
    prob = eig / max(eig.sum(),1e-12)
    stats = dict(z_std=float(z.std(axis=0).mean()), effective_rank=float(
        np.exp(-np.sum(prob*np.log(np.maximum(prob,1e-12))))),
        paired_mse=float(np.mean((pred-target)**2)) if align else None,
        shuffled_mse=float(np.mean((pred-target[rng.permutation(len(h))])**2)) if align else None)
    return w, dict(history=log,train_only=stats)


def predict(weights, inp):
    """No labels, next-state features or actual hidden state in the inference API."""
    x = np.clip((inp.x-weights["mean"])/weights["sd"],-5,5)
    h = inp.current.reshape(-1,4)
    return forward(weights,h,x.reshape(len(h),-1))[-1].reshape(x.shape[:-1])


def ridge_fit(train):
    x = np.concatenate([p.inp.ridge.reshape(-1,p.inp.ridge.shape[-1]) for p in train])
    y = np.concatenate([p.allowed.ravel() for p in train]).astype(float)
    center,sd = x.mean(axis=0),x.std(axis=0)
    sd[sd<1e-10] = 1
    x = (x-center)/sd
    coef = np.linalg.solve(x.T @ x+np.eye(x.shape[1]),x.T @ (y-y.mean()))
    return dict(center=center,sd=sd,coef=coef,intercept=y.mean())
