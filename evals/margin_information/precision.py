"""Error thresholds at each conflict activation, including a two-site budget."""
import json
from itertools import combinations
import numpy as np
from .frontier import conflicts,cost_at
from .study import OUT,csv_file


def compute():
    rows=[]
    for r in json.loads((OUT/"results.json").read_bytes()):
        end,a,b,w=conflicts(np.array(r["fail"]))
        if not len(w):
            continue
        cols=np.array(list(combinations(range(r["n"]),2)))
        with np.load(OUT/(r["name"]+"_"+r["style"]+".npz")) as d:
            for key in ("v","i"):
                y=d[key]
                one=np.full(r["n"],np.inf)
                two=np.full(len(cols),np.inf)
                all_sites=np.inf
                for j,p in enumerate(w):
                    gaps=abs(y[a[j]]-y[b[j]]).max(1)*.5
                    one=np.minimum(one,gaps)
                    two=np.minimum(two,np.maximum(gaps[cols[:,0]],gaps[cols[:,1]]))
                    all_sites=min(all_sites,gaps.max())
                    if j+1<len(w) and w[j+1]==p:
                        continue
                    for lev in r["levels"]:
                        if lev["sensor"]!=key:
                            continue
                        k=cost_at(lev["designs"],p)
                        eps=lev["err"]
                        if not ((k==1)==(one.max()>eps) and ((k or 999)<=2)==(two.max()>eps)
                                and (k is None)==(all_sites<=eps)):
                            raise ValueError("Independent budget check failed")
                    rows.append(dict(name=r["name"],style=r["style"],sensor=key,start_W=int(p),
                                     reserve_W=int(end-p),one=one.max(),two=two.max(),all=all_sites,
                                     best1=int(one.argmax()),best2=cols[two.argmax()].tolist()))
    csv_file("precision.csv",rows)
    return rows


if __name__=="__main__":
    print("Budget thresholds checked",len(compute()))
