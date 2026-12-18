"""Independent direct enumeration and evidence cross-checks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .data import OUT, get, save, EPS
from .study import features, observed, targets, limits, KS, LS


def read(k):
    return pd.read_csv(OUT/(k+".csv"))


def direct(p,cache,rows):
    # No nearest distances: enumerate reachable outcomes by incidence.
    name = p["name"]
    x, s = cache[name],cache[name+"_s"]
    t,prior,cut = targets(name)
    values, measured = features(x,p), features(observed(x,p),p)
    codes = limits(x,p,EPS)
    for blind in (True,False):
        ref = prior if blind else t
        states = np.arange(cut) if blind else np.arange(cut,len(x))
        dif = abs(s[ref,None]-s[None,states]).sum(2)
        for h in (1,3):
            future = dif<=h*p["speeds"]["p90"]
            may = np.column_stack([np.any(future & ((codes[states]&c)>0),1) for c in (1,2)])
            for (k,L),block in rows[rows.h==h].groupby(["k","L"]):
                match = np.ones((len(t),len(ref)),bool)
                for lag in range(L):
                    match &= (abs(measured[t-lag,None,:3+4*k]-values[None,ref-lag,:3+4*k])<=1).all(2)
                bits = (match @ may).astype(int) @ np.array([1,2])
                names = np.array(["empty","safe","fail","mixed"])
                z = block.sort_values("hour")
                assert np.array_equal(z.hour.values,t+1)
                assert np.array_equal(names[bits],z["blind" if blind else "status"].values)
                if not blind:
                    assert np.array_equal(names[may.astype(int) @ np.array([1,2])],z.full.values)


def main():
    g,d,w = read("grid"),read("detail"),read("continuous")
    assert (g.safe+g.fail+g.mixed==g.n).all() and (g.mixed>=g.full_mixed).all()
    keys = ["net","style","k","L","h","eps","shock","speed"]
    assert len(g)==18432 and not g.duplicated(keys).any()
    for col,sign in (("k",-1),("L",-1),("eps",1),("shock",1),("h",1),("radius",1)):
        group = [i for i in keys if i!=col and (col!="radius" or i not in ("h","speed","shock"))]
        change = g.sort_values(col).groupby(group).mixed.diff().dropna()
        assert (change*sign>=0).all()
    cache = np.load(OUT/"data.npz")
    for p in get("plans"):
        direct(p,cache,d[(d.net==p["name"])&(d["style"]==p["style"])])
    core = d[(d.k==0)&(d.L==1)]
    ok = core[core.in_budget==1]
    assert not ((ok.status=="safe") & (ok.actual==0)).any()
    assert not ((ok.status=="fail") & (ok.actual==1)).any()
    merge = w.merge(core,on=["net","style","hour","h"],validate="many_to_one")
    assert len(merge)==len(w)
    merge["global_lower"] = (merge.constructive==1)|((merge.local==0)&(merge.full=="mixed"))
    assert (merge.loc[merge.global_lower,"proof"]=="unresolved").all()
    assert len(get("paired_dss"))==len(read("directions"))
    assert get("dss")["witness_rows"]==int(w.constructive.sum())
    summary = merge.groupby(["net","h","local"])[["constructive","global_lower"]].sum().reset_index()
    summary = summary.rename(columns={"global_lower":"lower"})
    summary.to_csv(OUT/"bounds.csv",index=False)
    agg = g.groupby(["k","L","eps","h","shock","speed"])[
        ["n","safe","fail","mixed","full_mixed","outside"]].sum().reset_index()
    agg.to_csv(OUT/"summary.csv",index=False)
    html = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    (OUT/"experiment.html").write_text(html.replace("__GRID__",agg.to_json(orient="records"))
        .replace("__BOUNDS__",summary.to_json(orient="records")),encoding="utf8")
    stats = dict(grid=len(g), directly_checked=len(d)*2, windows=56, test_per_h=int(len(core)//2),
                 local=w[w.local==1].groupby("h").constructive.sum().tolist(),
                 unrestricted=merge[merge.local==0].groupby("h").global_lower.sum().tolist(),
                 dss=get("dss"))
    save("audit",stats)
    print(stats)


if __name__=="__main__":
    main()
