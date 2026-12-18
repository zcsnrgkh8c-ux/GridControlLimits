"""Residual graph predictor with four independent EMA target channels."""
from __future__ import annotations

import numpy as np
from evals.constraint_regions import network as base
from evals.phase_jepa import model as old

MODES=("local","local_jepa","graph","graph_jepa")
CHANNELS=8
RANGES=np.array([.010,.010,8.,.50])


def initialize(dim,seed):
    rng=np.random.default_rng(seed)
    w=base.initialize(dim,rng)
    # A separate generator preserves the exact baseline sampler and trunk initialization.
    extra=np.random.default_rng(seed+23000)
    w["g"]=extra.normal(0.,.13,(3*15,CHANNELS))
    w["gb"]=np.zeros(CHANNELS)
    w["c"]=np.concatenate((w["c"],extra.normal(0.,.09,(5*CHANNELS+4,old.WIDTH))))
    return w,rng


def physical_score(m):
    # +/- orientation matches feasible/infeasible. Units are p.u., p.u., %, %.
    return 2*np.arcsinh(m*base.UNITS/RANGES)


def convolution_inputs(graph,mode):
    # Graph stores X, P X, P^2 X for each selected vertex, P row-normalized by
    # physical edge coupling. Identity control uses the same vertex on every hop.
    if mode not in MODES:
        raise ValueError(mode)
    if mode.startswith("local"):
        graph=np.repeat(graph[...,:1,:],3,axis=-2)
    return graph.reshape(-1,45).astype(float,copy=False)


def forward(w,h,x,phys,graph,mode):
    features=convolution_inputs(graph,mode)
    spatial=np.tanh(features @ w["g"] + w["gb"])
    z=base.encode(w,h)
    skip=physical_score(phys)
    joint=np.concatenate((z.reshape(len(h),-1),x,spatial.reshape(len(h),-1),skip/3),axis=1)
    mid=np.tanh(joint @ w["c"]+w["cb"])
    pred=np.tanh(mid @ w["p"]+w["pb"]).reshape(-1,4,base.LAT)
    out=skip+(pred*w["d"]).sum(axis=2)+w["db"]
    return out,(features,spatial,z,joint,mid,pred)


def loss_grad(w,teacher,h,x,phys,graph,truth,mode):
    out,(features,spatial,z,joint,mid,pred)=forward(w,h,x,phys,graph,mode)
    task,ds=base.objective(out,truth,"heads")
    g={"d":(pred*ds[:,:,None]).sum(axis=0),"db":ds.sum(axis=0)}
    dp=ds[:,:,None]*w["d"]
    alignment=0.
    if mode.endswith("_jepa"):
        delta=pred-base.encode(teacher,truth)
        alignment=np.mean(delta**2)
        dp+=2*old.ALIGN*delta/delta.size
    dp=(dp*(1-pred**2)).reshape(len(x),-1)
    g["p"],g["pb"]=mid.T @ dp,dp.sum(axis=0)
    dm=(dp @ w["p"].T)*(1-mid**2)
    g["c"],g["cb"]=joint.T @ dm,dm.sum(axis=0)
    dj=dm @ w["c"].T
    dg=dj[:,-5*CHANNELS-4:-4].reshape(-1,CHANNELS)*(1-spatial**2)
    g["g"],g["gb"]=features.T @ dg,dg.sum(axis=0)
    dz=dj[:,:old.LATENT].reshape(z.shape)
    centered=z-z.mean(axis=0)
    sd=np.sqrt(np.mean(centered**2,axis=0)+1e-6)
    shortage=np.maximum(.25-sd,0)
    dz-=.5*centered*(shortage/sd)/z.size
    de=dz*(1-z**2)
    g["e"],g["eb"]=(de*h[:,:,None]).sum(axis=0),de.sum(axis=0)
    total=task+old.ALIGN*alignment+.25*np.mean(shortage**2)
    return float(total),g,dict(task=float(task),alignment=float(alignment),std=float(sd.mean()))


def fit(data,linear,graph,seed,mode,steps=old.STEPS):
    w,rng=initialize(data.x.shape[-1],seed)
    teacher={k:w[k].copy() for k in ("e","eb")}
    m={k:np.zeros_like(v) for k,v in w.items()}
    v={k:np.zeros_like(b) for k,b in w.items()}
    log=[]
    linear=linear.reshape(-1,3,4)
    graph=graph.reshape(-1,3,5,3,15)
    if len(graph)!=len(data.labels) or len(linear)!=len(graph):
        raise ValueError("Packet shapes are not aligned")
    for t in range(1,steps+1):
        idx=np.concatenate([rng.choice(q,len(range(j,old.BATCH,len(data.groups))))
                            for j,q in enumerate(data.groups)])
        loss,g,extra=loss_grad(w,teacher,data.now[idx].reshape(-1,4),data.x[idx].reshape(3*old.BATCH,-1),
                 linear[idx].reshape(-1,4),graph[idx].reshape(-1,5,3,15),data.target[idx].reshape(-1,4),mode)
        if not np.isfinite(loss):
            raise ArithmeticError("Divergent training")
        lr=old.LR*(.3+.7*(1+np.cos(np.pi*t/steps))/2)
        for k in w:
            m[k]=.9*m[k]+.1*g[k]
            v[k]=.999*v[k]+.001*g[k]**2
            w[k]-=lr*(m[k]/(1-.9**t)/(np.sqrt(v[k]/(1-.999**t))+1e-8)+1e-4*w[k])
        for k in teacher:
            teacher[k]=old.EMA*teacher[k]+(1-old.EMA)*w[k]
        if t==1 or t%200==0 or t==steps:
            log.append(dict(step=t,loss=loss,**extra))
    w.update(mean=data.mean,sd=data.sd)
    return w,log


def predict(w,inp,linear,graph,mode):
    """Only action-conditioned pre-state inputs are supplied at inference."""
    x=np.clip((inp.x-w["mean"])/w["sd"],-5,5)
    result,_=forward(w,inp.current.reshape(-1,4),x.reshape(-1,x.shape[-1]),linear.reshape(-1,4),
                     graph.reshape(-1,5,3,15),mode)
    return result.reshape(linear.shape)
