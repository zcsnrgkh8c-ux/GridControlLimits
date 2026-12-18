"""Pair characterization, necessary/sufficient conflicts, conditional loss bounds."""
from itertools import product
import csv
import json
import numpy as np
from .config import OUT,EPS,RHO,Tube,networks,model,windows,E

MODES=("none","one","all")


def merge(c):
    return np.maximum(c[:,0,None],c[None,:,1])


def commissioning(y,hi,eps=.002):
    """Single-sensor design uses only center states from the first window."""
    vals=merge(hi)
    i,j=np.where(vals<hi.max(1).min())
    if not len(i):
        return 0
    g=abs(y[i]-y[j]).max(2)
    ratings=np.where(g<=2*eps,vals[i,j,None],hi.max(1).min()).min(0)
    return int(ratings.argmax())


def distance(y,r,site,outer):
    """Thresholds for possible (outer) or proven (inner) collision of two boxes."""
    gap=abs(y[:,None]-y[None,:])
    rad=r[:,None]+r[None,:]
    half=((gap-rad if outer else gap+rad).max(3))*.5
    return dict(none=np.zeros(half.shape[:2]),one=half[:,:,site],all=half.max(2))


def eliminated(f,s,d,j,hi,physical_lo):
    """All states in an hour violate this action by or before the same test power."""
    p=np.minimum(physical_lo,hi*1.075)
    peak=abs(s)+d
    peak[:,j]+=p
    if (peak@f.za.T).max()>=(.8*E)**2:
        return np.zeros(len(s),bool)
    try:
        pt=f.injection(s,j,p)
        return f.enclose(pt,pt,d)[1]
    except ArithmeticError:
        # No exclusion. The lower-capacity proof does not use this screen.
        return np.zeros(len(s),bool)


def bounds(low,high,witness,possible,certain,forced,eps):
    """Rows/columns index a state where A/B respectively can fail.
    high and witness are bounds at realizable states, not uniform over a box.
    forced[:,a] means action a has been proved BAD for the entire box by C_lo.
    """
    phys_lo=float(low.max(1).min())
    phys_hi=float(min(high.max(1).min(),witness.max(1).min()))
    ok=possible<=eps
    candidate=merge(low)
    raw=float(np.min(candidate[ok]))
    # If B is already bad on the row, A cannot fail there before C*.
    eligible=ok & ~forced[:,1,None] & ~forced[None,:,0]
    price=float(np.min(candidate[eligible],initial=np.inf))
    inner=merge(np.vstack((high,witness)))
    active=np.where(certain<=eps,inner,np.inf)
    pair=np.unravel_index(active.argmin(),active.shape)
    info_hi=min(phys_hi,float(active[pair]))
    info_lo=min(phys_lo,price)
    if phys_lo<=0 or phys_hi<phys_lo or info_hi<info_lo:
        raise ArithmeticError("Inverted capacity interval")
    lb=max(0.,phys_lo-info_hi)
    ub=max(0.,phys_hi-price)
    rl=lb/phys_lo
    ru=ub/phys_hi
    if lb>ub+1e-6 or rl>ru+1e-10:
        raise ArithmeticError("Inverted loss interval")
    return dict(full_lo=phys_lo,full_hi=phys_hi,info_lo=info_lo,info_hi=info_hi,
                loss_lo=lb,loss_hi=ub,eta_lo=rl,eta_hi=ru,plain_hi=phys_hi-raw,
                witness_i=int(pair[0]),witness_j=int(pair[1]))


def summarize(net,c,style,data,site,begin,end,refined=None):
    f=Tube(c)
    sl=slice(begin,end)
    s=f.demand()[sl]
    y=data["y"][sl]
    noise=data["noise"][sl]
    high=data["hi"][sl]
    node=int(data["node"])
    rows=[]
    for r,rho in enumerate(RHO):
        if refined is not None and rho!=.05:
            continue
        low=data["low"][r,sl]
        witness=data["witness"][r,sl]
        d=abs(s)*rho
        forced=np.stack([eliminated(f,s,d,f.index(node,a),high[:,a],low.max(1).min())
                         for a in (0,1)],axis=1)
        radius=data["radius"][r,sl]
        vy=[y,data["wy"][r,sl]]
        vn=[noise,data["wn"][r,sl]]
        if refined is not None:
            low=refined["low"][sl]
            radius=refined["radius"][sl]
            witness=np.vstack([witness,*refined["vals"][:,sl]])
            vy.extend(refined["volts"][:,sl])
            vn.extend(refined["errs"][:,sl])
            forced|=np.stack([eliminated(f,s,d,f.index(node,a),high[:,a],low.max(1).min())
                              for a in (0,1)],axis=1)
        if forced.all(1).any():
            raise ArithmeticError("No action despite common lower bound")
        outer=distance(y,radius,site,True)
        inner=distance(np.vstack(vy),np.vstack(vn),site,False)
        for mode,eps in product(MODES,EPS):
            b=bounds(low,high,witness,outer[mode],inner[mode],forced,eps)
            for k in ("witness_i","witness_j"):
                idx=b[k]
                b[k]=str(begin+idx%(end-begin)+1)+("","+","a","b")[idx//(end-begin)]
            rows.append(dict(feeder=net.label,style=style,first=begin+1,last=end,
                         window="design" if not begin else "test",rho=rho,eps=eps,mode=mode,
                         site=site,site_bus=net.buses[site],**b))
    return rows


def write(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def freeze(meta):
    plans=[]
    for rec in meta:
        if "error" in rec:
            continue
        name=rec["net"]
        end=windows(name.split("_")[0])[0][1]
        with np.load(OUT/(name+"_"+rec["style"]+".npz")) as z:
            idx=commissioning(z["y"][:end],z["hi"][:end])
        plans.append(dict(feeder=name,style=rec["style"],site=idx,bus=rec["buses"][idx],through=end))
    write("placements.csv",plans)
    return plans


def main(projected=False):
    meta=json.loads((OUT/"networks.json").read_bytes())
    plans=freeze(meta)
    rows=[]
    for net in networks():
        c=model(net)
        for plan in plans:
            if net.label!=plan["feeder"]:
                continue
            style=plan["style"]
            with np.load(OUT/(net.label+"_"+style+".npz")) as z:
                data=dict(z)
            refined=None
            if projected:
                with np.load(OUT/(net.label+"_"+style+"_projection.npz")) as z:
                    refined=dict(z)
            for a,b in windows(net.label.split("_")[0]):
                rows+=summarize(net,c,style,data,plan["site"],a,b,refined)
    stem="projected" if projected else "bounds"
    write(stem+".csv",rows)
    (OUT/(stem+".json")).write_text(json.dumps(rows,allow_nan=False))
    print(len(plans),"plans",len(rows),"rows")


if __name__=="__main__":
    import sys
    main("--projected" in sys.argv)
