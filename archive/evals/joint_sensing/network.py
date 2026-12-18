"""Same joint network and optimizer in both arms. JEPA adds an EMA latent target."""
import numpy as np
from evals.constraint_regions.network import satisfies

STEPS = 1500
BATCH = 128
WIDTH = 40
LATENT = 12
ALIGN = .35


def init(dim,seed):
    rng=np.random.default_rng(seed)
    w={}
    for name,inputs,outputs in (("e",4,LATENT),("h",dim+LATENT,WIDTH),
                                ("p",WIDTH,LATENT),("r",LATENT,4),("v",LATENT,1)):
        w[name]=rng.normal(0,.05 if name=="r" else 1/np.sqrt(inputs),(inputs,outputs))
        w[name+"b"]=np.zeros(outputs)
    return w


def encode(w,x):
    return np.tanh((x/3)@w["e"]+w["eb"])


def forward(w, x, before, phys):
    z=encode(w,before)
    joint=np.concatenate((x,z),axis=-1)
    h=np.tanh(joint@w["h"]+w["hb"])
    pred=np.tanh(h@w["p"]+w["pb"])
    margin=phys+pred@w["r"]+w["rb"]
    # Symmetric pooling of all three candidate actions for this possible message.
    pooled=pred.reshape(-1,3,LATENT).mean(1)
    value=(pooled@w["v"]+w["vb"]).ravel()
    return margin,value,(z,joint,h,pred,pooled)


def loss_grad(w,teacher,x,before,phys,y,align):
    margin,value,(z,joint,h,pred,pooled)=forward(w,x,before,phys)
    residual=margin-y
    weight=1+5*np.exp(-np.abs(y))
    norm=weight.sum()
    reg=(weight*(np.sqrt(1+residual**2)-1)).sum()/norm
    dm=weight*residual/np.sqrt(1+residual**2)/norm
    # Whether the message admits any common action at this power.
    target=satisfies(y).all(-1).reshape(-1,3).any(1).astype(float)
    task=np.mean(np.logaddexp(0,value)-value*target)
    dv=.04*(1/(1+np.exp(-value))-target)[:,None]/len(value)
    g=dict(v=pooled.T@dv,vb=dv.sum(0),r=pred.T@dm,rb=dm.sum(0))
    dp=dm@w["r"].T+np.repeat(dv@w["v"].T,3,axis=0)/3
    # Detached encoder on actual post-action margins is never used by forward().
    delta=pred-encode(teacher,y)
    aux=np.mean(delta**2)
    dp+=align*2*delta/delta.size
    da=dp*(1-pred**2)
    g["p"],g["pb"]=h.T@da,da.sum(0)
    dh=(da@w["p"].T)*(1-h**2)
    g["h"],g["hb"]=joint.T@dh,dh.sum(0)
    dz=(dh@w["h"].T)[:,-LATENT:]
    centered=z-z.mean(0)
    sd=np.sqrt((centered**2).mean(0)+1e-6)
    short=np.maximum(.25-sd,0)
    dz-=.5*centered*(short/sd)/z.size
    de=dz*(1-z**2)
    g["e"],g["eb"]=(before/3).T@de,de.sum(0)
    loss=reg+.04*task+align*aux+.25*np.mean(short**2)
    return loss,g,dict(reg=float(reg),availability=float(task),alignment=float(aux),
                       encoder_std=float(sd.mean()),predictor_std=float(pred.std(0).mean()))


def fit(batch,seed,align,steps=STEPS):
    x,now,phys,target,weights=batch
    mean=x.mean((0,1))
    sd=np.maximum(.05,x.std((0,1)))
    x=np.clip((x-mean)/sd,-5,5)
    w=init(x.shape[-1],seed)
    teacher={k:w[k].copy() for k in ("e","eb")}
    first={k:np.zeros_like(v) for k,v in w.items()}
    second={k:np.zeros_like(v) for k,v in w.items()}
    # Equal mass per group and policy, replicated by hidden-state membership.
    rng=np.random.default_rng(seed+37)
    idx=rng.choice(len(x),(steps,BATCH),p=weights/weights.sum())
    logs=[]
    for t,ix in enumerate(idx,1):
        args=[a[ix].reshape(-1,a.shape[-1]) for a in (x,now,phys,target)]
        loss,grad,info=loss_grad(w,teacher,*args,align)
        if not np.isfinite(loss):
            raise ArithmeticError("Diverged")
        lr=.003*(.2+.8*(1+np.cos(np.pi*t/steps))/2)
        for k in w:
            first[k]=.9*first[k]+.1*grad[k]
            second[k]=.999*second[k]+.001*grad[k]**2
            w[k]-=lr*(first[k]/(1-.9**t)/(np.sqrt(second[k]/(1-.999**t))+1e-8)+1e-4*w[k])
        for k in teacher:
            teacher[k]=.99*teacher[k]+.01*w[k]
        if t in (1,steps) or t%500==0:
            logs.append(dict(step=t,loss=float(loss),**info))
    w.update(mean=mean,sd=sd)
    return w,logs


def predict(w,ctx):
    shape=ctx.physics.shape
    x=ctx.x.reshape(-1,ctx.x.shape[-1])
    x=np.clip((x-w["mean"])/w["sd"],-5,5)
    outs=[]; values=[]
    for start in range(0,len(x),18000):
        sl=slice(start,start+18000)
        m,v,_=forward(w,x[sl],ctx.now.reshape(-1,4)[sl],ctx.physics.reshape(-1,4)[sl])
        outs.append(m)
        values.append(v)
    result=np.concatenate(outs).reshape(shape)
    value=np.concatenate(values).reshape(shape[:2])
    if not np.isfinite(result).all() or not np.isfinite(value).all():
        raise ValueError("Nonfinite network prediction")
    return result,value
