"""Recount main certificates by direct subset enumeration from the raw signal cache."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from .prepare import get, save, OUT, RAD, table
from .frontier import anchors


def main():
    cache = np.load(OUT/"signals.npz")
    data = [r for r in get("frontier") if r["sample"]=="test" and r["policy"]=="through"]
    checked, table_rows = 0, []
    for p in get("plans"):
        name, style = p["name"], p["style"]
        stats = [r for r in data if r["net"]==name and r["style"]==style]
        rows = [r for r in get("windows") if r["net"]==name and r["style"]==style]
        assert [r["first"] for r in rows]==[49,73,97,121,145]
        t = anchors(rows[2:])
        yes, no = t[t[:,1]==1,0], t[t[:,1]==0,0]
        if not len(yes):
            assert not stats
            continue
        x = cache[name]
        ids = p["branches"]
        diffs = []
        for d in range(1,7):
            diff = abs(x[yes[:,None]-d]-x[no[None,:]-d])/(RAD*2)
            diffs.append(diff.reshape(-1, len(x[0]),7))
        for r in stats:
            h, L = r["h"], r["L"]
            Y = np.concatenate([np.max(diffs[j:j+L], axis=0) for j in range(h)])
            rem = Y[:, p["site"], :3].max(1)<=1
            q = {"I":slice(3,6),"Z":slice(6,7),"IZ":slice(3,7)}[r["mode"]]
            C = Y[rem][:,ids,q].max(2)>r["scale"]
            assert rem.sum()==r["baseline"] and (~C[:,ids.index(p["fixed"])]).sum()==r["fixed"]
            assert (~C.any(1)).sum()==r["impossible"]
            if r["n"] is None:
                assert not C.any(1).all()
            else:
                assert C[:,[ids.index(j) for j in r["placement"]]].any(1).all()
                if r["n"]:
                    distinct = np.unique(C.T,axis=0)
                    assert not any(distinct[list(ix)].any(0).all() for ix in
                                   combinations(range(len(distinct)),r["n"]-1))
            checked += 1
        for mode in ("I","Z","IZ"):
            for scale in (.5,1,2,5):
                selected = [r for r in stats if r["mode"]==mode and r["scale"]==scale]
                for k in range(4):
                    ok = [r for r in selected if r["n"] is not None and r["n"]<=k]
                    table_rows.append(dict(net=name,style=style,mode=mode,scale=scale,budget=k,
                        **{f"H_at_L{L}":max([r["h"] for r in ok if r["L"]==L], default=0)
                           for L in range(1,5)},
                        **{f"L_at_H{h}":min([r["L"] for r in ok if r["h"]==h], default=None)
                           for h in range(1,4)}))
    assert checked==len(data)
    table("inverse",table_rows)
    old = [r for r in get("encounters") if r["L"]==r["prefix"]]
    assert len(old)==13 and sum(r["both"]>1 for r in old)==12
    detail = get("predictions")
    scores = [r for r in get("scores") if r["seed"]==0]
    for r in scores:
        chosen = [v for v in detail if all(v[k]==r[k] for k in ("mode","method","L","h"))]
        assert len(chosen)==16
        label = np.concatenate([v["actual"] for v in chosen]).astype(bool)
        flags = np.concatenate([v["flagged"] for v in chosen]).astype(bool)
        assert (label.sum(), (~label).sum(), flags[label].sum(), flags[~label].sum()) == (
            11,725,r["tp"],r["fp"])
    report = dict(certificates=checked, forecasts=len(scores), forks=len(get("forks")),
                  dss=get("dss"))
    save("audit",report)
    print(report)
    html = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    (OUT/"experiment.html").write_text(html.replace("__DATA__", json.dumps(data)),encoding="utf8")


if __name__=="__main__":
    main()
