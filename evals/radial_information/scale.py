"""Additional size controls, plus sufficient conditions independent of branch count."""
import json
import numpy as np
from .network import CASES, E, ERR, OUT, PAIRS, Tree, Feeder, demand
from .sensors import bounds


def extended(n,kind):
    if n<12 or kind not in ("split","spine","short"):
        raise ValueError("Unexpected family")
    # 7 and 8 are end buses. All other non-root buses carry some background load.
    internal=[i for i in range(1,n) if i not in (7,8)]
    parent=[-1]*n
    r=np.zeros(n)
    r[0]=2.
    for j,i in enumerate(internal):
        parent[i]=0 if j==0 else internal[(j-1)//2 if kind=="split" else j-1]
        r[i]=4. if j==0 else (2. if kind=="split" else 30./(n-4))
    parent[7:9]=[internal[-1]]*2
    # Force distinct primary laterals in the binary tree.
    if kind=="split":
        for idx,leaf in enumerate((7,8)):
            bus=internal[1+idx]
            while True:
                children=[b for b in internal if parent[b]==bus]
                if not children:
                    break
                bus=children[idx%len(children)]
            parent[leaf]=bus
    r[7:9]=[32.,30.]
    if kind=="short":
        r*=.04
    return Tree(f"{kind}_{n}",tuple(parent),tuple(r.tolist()),.08)


def inputs(n):
    s,d=demand()
    if n!=9:
        s=np.pad(s,((0,0),(0,n-9),(0,0)))
        d=np.pad(d,((0,0),(0,n-9),(0,0)))
        ids=[i for i in range(1,n) if i not in (7,8)]
        s[:,ids]=300./len(ids)
        d[:,ids]=90./len(ids)
    post=np.repeat(s[:,None],3,axis=1)
    post[:,:,7]+=12000*np.eye(3)
    return s,d,post,np.broadcast_to(d[:,None],post.shape)


def rule(t):
    f=Feeder(t)
    s,d,post,rad=inputs(f.n)
    m=f.evaluate(s,d,post,rad)
    good=np.array([[a not in pair for a in range(3)] for pair in PAIRS])
    if not np.array_equal(good,m["guaranteed"]) or not np.array_equal(~good,m["fails"]):
        raise AssertionError("Labels changed")
    rho=.05
    flat=(s+d).reshape(9,-1)
    pre=float(np.max(flat@abs(f.z).T)/E**2)
    after=float(np.max((post+rad)[good].reshape(-1,f.n*3)@abs(f.z).T)/E**2)
    if max(pre,after)>=rho*(1-rho):
        raise AssertionError("Cannot certify voltage criterion")
    nominal=s.sum(1)/E
    radius=d.sum(1)/E+(s+d).sum(1)*rho/((1-rho)*E)
    upper=float((nominal+radius)[good].max())
    lower=float((nominal-radius)[~good].min())
    if not upper+1<35<lower-1:
        raise AssertionError("No common threshold")
    if not ((m["current"][:,:3]+m["current_radius"][:,:3]+1)[good]<35).all():
        raise AssertionError("Current mismatch on unoccupied phase")
    if not ((m["current"][:,:3]-m["current_radius"][:,:3]-1)[~good]>35).all():
        raise AssertionError("Current mismatch on occupied phase")
    result=bounds(m,ERR)
    if pre<=ERR*(1-ERR) and result["center"]["sites"] is not None:
        raise AssertionError("Inconsistent voltage impossibility")
    return dict(name=t.name,n=f.n,pre=pre,after=after,collapse=pre<=ERR*(1-ERR),
                hi_free=upper,lo_occupied=lower,intervals=result["intervals"],
                places=result["outer"]["sites"],tests=result["outer"]["on_sites"])


def main():
    records=[rule(t) for t in CASES+[extended(n,kind) for n in (33,65,129)
                                    for kind in ("split","spine","short")]]
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"scale.json").write_text(json.dumps(records,indent=2,allow_nan=False),encoding="utf-8")
    print("Worst beta",max(r["after"] for r in records))
    print("Collapse",[(r["name"],r["pre"]) for r in records if r["collapse"]])
    for row in records[16:]:
        print(row["name"],row["intervals"],row["places"])


if __name__=="__main__":
    main()
