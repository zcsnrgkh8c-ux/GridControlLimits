"""Hold out entire time blocks. Evaluate a frozen rule as well as conditional bounds."""
from itertools import product
import numpy as np
import json
from .config import OUT,windows
from .bounds import write
from .projection import R

EPS=.002


def window(raw,proj,site,first,last):
    t=slice(first-1,last)
    low=proj["low"][t]
    outer=(raw["y"][t,site],EPS+proj["radius"][t,site])
    pts=np.vstack([raw["hi"][t],raw["witness"][R,t],*proj["vals"][:,t]])
    center=np.vstack([raw["y"][t,site],raw["wy"][R,t,site],*proj["volts"][:,t,site]])
    rad=np.vstack([raw["noise"][t,site],raw["wn"][R,t,site],*proj["errs"][:,t,site]])
    # A reported reading in the contracted interval is attainable despite PF residual.
    if np.any(rad>=EPS):
        raise ArithmeticError("Inaccurate witness")
    return (low,*outer),(pts,center,EPS-rad)


def cross(x,y):
    cap,u,r=x
    other,v,s=y
    meet=(abs(u[:,None]-v[None,:])<=r[:,None]+s[None,:]).all(2)
    return min(np.maximum(cap[:,a,None],other[None,:,1-a])[meet].min(initial=np.inf)
               for a in (0,1))


def fixed(d,t,w):
    """Pick A by default. A possibly failing compatible design box triggers B."""
    cap,u,r=d
    power=.99*min(cross(d,d),cap.max(1).min())
    tr=cap[:,0]<=power
    u,r=u[tr],r[tr]
    low,v,s=t
    # A guaranteed B decision if a single trigger contains the test box.
    contained=(abs(v[:,None]-u)+s[:,None]<=r).all(2).any(1)
    overlap=(abs(v[:,None]-u)<=s[:,None]+r).all(2).any(1)
    proof=((contained|(low[:,0]>power))&(~overlap|(low[:,1]>power))).all()
    high,v,s=w
    b_possible=(abs(v[:,None]-u)<=s[:,None]+r).all(2).any(1)
    a_possible=np.zeros(len(v),bool)
    for sign in [(0,0,0),*product((-1,1),repeat=3)]:
        a_possible|=~(abs((v+s*sign)[:,None]-u)<=r).all(2).any(1)
    fail=((a_possible&(high[:,0]<=power))|(b_possible&(high[:,1]<=power))).any()
    if proof and fail:
        raise AssertionError("Inconsistent frozen-policy claims")
    return power,len(u),"safe" if proof else ("fails" if fail else "unknown")


def main():
    data=json.loads((OUT/"projected.json").read_bytes())
    rows=[]
    for case in [q for q in data if q["mode"]=="one" and q["eps"]==EPS and q["window"]=="test"]:
        name,style,site=[case[k] for k in ("feeder","style","site")]
        fit=next(x for x in data if (x["feeder"],x["style"],x["mode"],x["eps"],x["window"])==
                 (name,style,"one",EPS,"design"))
        assert fit["last"]<case["first"] and fit["site"]==site
        stem=name+"_"+style
        with np.load(OUT/(stem+".npz")) as x, np.load(OUT/(stem+"_projection.npz")) as y:
            d,dw=window(x,y,site,1,fit["last"])
            t,tw=window(x,y,site,case["first"],case["last"])
        lo=min(fit["info_lo"],case["info_lo"])
        hi=min(fit["info_hi"],case["info_hi"])
        joint_lo=max(0.,lo-cross(dw,tw))
        joint_hi=max(0.,hi-cross(d,t))
        if joint_hi<joint_lo:
            raise AssertionError("Invalid cross-window interval")
        transfer=("above" if case["eta_lo"]>fit["eta_hi"] else
                  "below" if case["eta_hi"]<fit["eta_lo"] else
                  "inside" if case["eta_hi"]<=fit["eta_hi"] and case["eta_lo"]>=fit["eta_lo"]
                  else "overlap")
        p,num,result=fixed(d,t,tw)
        status=("impossible" if p>=case["full_hi"] else
                "feasible" if p<case["full_lo"] else "unknown")
        rows.append(dict(feeder=name,style=style,first=case["first"],last=case["last"],site=site,
                    design_lo=fit["eta_lo"],design_hi=fit["eta_hi"],test_lo=case["eta_lo"],
                    test_hi=case["eta_hi"],transfer=transfer,
                    common_rule_penalty_lo_W=joint_lo,common_rule_penalty_hi_W=joint_hi,
                    frozen_W=p,triggers=num,frozen=result,physical=status))
    write("transfer.csv",rows)
    (OUT/"transfer.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    from collections import Counter
    print(Counter(r["transfer"] for r in rows))
    print(Counter((r["frozen"],r["physical"]) for r in rows))
    print(Counter("positive" if r["common_rule_penalty_lo_W"]>0 else "zero" if r["common_rule_penalty_hi_W"]==0 else "unresolved" for r in rows))


if __name__=="__main__":
    main()
