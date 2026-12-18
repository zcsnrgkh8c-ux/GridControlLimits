"""Calculate input enclosures and genuine corner witnesses for every hour."""
from .config import OUT,STYLES,RHO,networks,sites,model,Tube,E
import numpy as np
import json
from time import perf_counter


def readings(f,s,d):
    p=f.point(s)
    safe,_,dv,_=f.enclose(p,p,d)
    if not safe.all():
        raise ArithmeticError("Initial set not safe")
    shape=(len(s),-1,3)
    return abs(p.v).reshape(shape)/E,dv.reshape(shape)/E


def process(net,style):
    c=model(net)
    f=Tube(c)
    s=f.demand()
    node=int(sites(c,net,style)[0])
    idx=[f.index(node,a) for a in (0,1)]
    hi=np.stack([f.nominal_upper(s,j) for j in idx],axis=1)
    qmax=0.
    for a,j in enumerate(idx):
        peak=abs(s)*(1+max(RHO))
        peak[:,j]+=hi[:,a]
        qmax=max(qmax,float((peak@f.za.T).max()/(.8*E)**2))
    if qmax>=1:
        raise ArithmeticError("Unable to identify branch")
    center,noise=readings(f,s,abs(s)*0)
    row=[]
    for rho in RHO:
        d=abs(s)*rho
        low=np.stack([f.path(s,j,hi[:,a],d) for a,j in enumerate(idx)],axis=1)
        if not (low<hi).all():
            raise ArithmeticError("Bounds inverted")
        _,radius=readings(f,s,d)
        plus=s*(1+rho)
        if rho:
            witness=np.stack([f.witness(plus,j,hi[:,a]) for a,j in enumerate(idx)],axis=1)
            wy,wn=readings(f,plus,0*d)
        else:
            witness=hi.copy()
            wy,wn=center,noise
        if not (witness>=low).all():
            raise ArithmeticError("Witness out of bounds")
        row.append(dict(low=low,radius=radius,witness=witness,wy=wy,wn=wn))
    dest=OUT/(net.label+"_"+style+".npz")
    np.savez_compressed(dest,hi=hi,y=center,noise=noise,node=node,
                        **{k:np.stack([r[k] for r in row]) for k in row[0]})
    return dict(net=net.label,style=style,amps=f.rating,n=len(net.parent),count=net.count,
                node=node,load_nodes=int(net.has_load.sum()),qmax=qmax,tube_q=f.max_q,
                gap0=float((hi-row[0]["low"]).max()),buses=net.buses)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    rows=[]
    start=perf_counter()
    for net in networks():
        for style in STYLES:
            try:
                r=process(net,style)
                print(r["net"],style,round(r["qmax"],3),round(r["gap0"],2),
                      round(perf_counter()-start,2),flush=True)
            except ArithmeticError as ex:
                r=dict(net=net.label,style=style,error=str(ex))
                print(r,flush=True)
            rows.append(r)
    (OUT/"networks.json").write_text(json.dumps(rows,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
