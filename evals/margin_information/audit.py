"""Verified downloads, equal-duration blocks, decoder audits and example witnesses."""
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter
import numpy as np
from .feeders import SRC,OUT,HASH
from .frontier import trace,conflicts,coalesce
from .study import csv_file


def download():
    import requests
    SRC.mkdir(exist_ok=True,parents=True)
    url="https://data.mendeley.com/public-api/zip/gspyzvvrhm/download/1"
    response=requests.get(url,timeout=90)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        for area,digest in HASH.items():
            k=next(k for k in z.namelist() if k.endswith("/"+area+".rar"))
            blob=z.read(k)
            if hashlib.sha256(blob).hexdigest()!=digest:
                raise ValueError("Digest mismatch")
            (SRC/(area+".rar")).write_bytes(blob)


def check():
    data=json.loads((OUT/"results.json").read_bytes())
    days=[]
    tests=0
    for r in data:
        fail=np.array(r["fail"])
        with np.load(OUT/(r["name"]+"_"+r["style"]+".npz")) as d:
            v,i=d["v"],d["i"]
        # At every design's last watt compare pairwise feasibility with the
        # intersection of every measurement box. Incompatibility must be absent.
        for q in r["levels"]:
            ys={"v":v,"i":i}[q["sensor"]]
            steps=q["designs"]
            for j,step in enumerate(steps):
                last=(steps[j+1]["start"] if j+1<len(steps) else r["end"])-1
                ok=fail>last
                if step["cost"] is None:
                    a,b=np.array(step["pair"])-1
                    y=(ys[a]+ys[b])/2
                    assert (abs(ys[[a,b]]-y)<=q["err"]+1.e-12).all()
                    assert not (ok[a]&ok[b]).any()
                else:
                    left=ys[~ok[:,1]][:,step["sites"]]
                    right=ys[~ok[:,0]][:,step["sites"]]
                    for z in left:
                        assert not (np.minimum(z+q["err"],right+q["err"])>=
                                    np.maximum(z-q["err"],right-q["err"])).all((1,2)).any()
                tests+=1
        for j in range(0,len(fail),24):
            f=fail[j:j+24]
            seq=trace(f,v[j:j+24],.002)
            days.append(dict(name=r["name"],style=r["style"],day=j//24+1,
                             end_W=conflicts(f)[0],last=seq[-1]["cost"] if seq[-1]["cost"] is not None else "blind",
                             steps=json.dumps(coalesce(seq))))
    csv_file("blocks.csv",days)
    print(tests,"placement or impossibility checks",len(days),"day blocks")
    print(Counter(q["last"] for q in days if q["name"].startswith("Rural")))


if __name__=="__main__":
    if "--download" in sys.argv:
        download()
    else:
        check()
