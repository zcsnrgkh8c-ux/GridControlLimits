"""Freeze controls and physical outcomes for disjoint networks."""
import csv
import json
from pathlib import Path
import numpy as np
from evals.spacetime_information.prepare import get as old, load, PAST, branches, negative, RAD
from evals.validity_information.config import read_data, model, Tube, E, EPS, STYLES, split, decide
from evals.validity_information.design import commission
from evals.validity_information.replay import paths

OUT = Path(__file__).resolve().parents[2]/"outputs"/"information-20261218-predictability"


def save(name, data):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/(name+".json")).write_text(json.dumps(data, allow_nan=False, indent=1), encoding="utf8")


def get(name):
    return json.loads((OUT/(name+".json")).read_bytes())


def table(name, rows):
    with (OUT/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def networks():
    seen = PAST | {p["name"] for p in old("plans")+load("plans")}
    for area in ("Rural","Urban"):
        nets, _ = read_data(area)
        free = [n for n in nets if n.label not in seen]
        if area == "Rural":
            subset = [n for n in free if n.has_load.sum() in (7,8,9,51,52,53,54,55,56)]
            assert len(subset)==8
        else:
            subset = [n for n in free if 18<=n.has_load.sum()<=25][:4]
            assert len(subset)==4
        yield from subset


def hours(name):
    if name.startswith("Rural"):
        return 96, [(96,120),(120,144),(144,168)]
    return 12, [(12,24)]


def prepare(n):
    f = Tube(model(n))
    s = f.demand()
    pt = f.point(s)
    if not f.enclose(pt,pt,abs(s)*0)[0].all():
        raise ArithmeticError("pre-state")
    v = pt.v.reshape(len(s), -1, 3)
    amps = np.einsum("hkp,jk->hjp", pt.i.reshape(len(s), -1, 3), f.c.a)
    x = np.concatenate((abs(v)/E, abs(amps), negative(v)[...,None]), axis=2)
    design = split(n.label)[0]
    ids = branches(n)
    rank = ids[np.argsort(-x[:design,ids,3:6].max((0,2)), kind="stable")]
    if len(rank)<4:
        raise ArithmeticError("insufficient branches")
    norm = s/(1000*n.kva)
    speed = abs(np.diff(norm[:design],axis=0)).sum(1)
    plans = []
    idx = int(n.label.split("_T")[1])
    for style in STYLES:
        p = commission(n, style)
        good = paths(f,s,pt,p,f.point)
        y = x[:,p["site"],:3]
        noise = np.random.default_rng([2026121809,idx,0]).uniform(-EPS,EPS,y.shape)
        actions = [decide(r,p) for r in y+noise]
        p.update(sites=rank[:4].tolist(), kva=n.kva, loads=int(n.has_load.sum()),
                 buses_selected=[n.buses[j] for j in rank[:4]],
                 speeds=dict(zip(("zero","p50","p90","max"),[0., *np.quantile(speed,[.5,.9,1]).tolist()])),
                 actions=actions, feasible=good.astype(int).tolist(),
                 actual=good[np.arange(len(s)),actions].astype(int).tolist())
        plans.append(p)
    return plans, x, norm


def main():
    params, data = [], {}
    for net in networks():
        p,x,s = prepare(net)
        params.extend(p)
        data[net.label] = x
        data[net.label+"_s"] = s
        print(net.label,len(net.buses),net.has_load.sum(),[len(q["triggers"]) for q in p],flush=True)
    save("plans",params)
    np.savez_compressed(OUT/"data.npz", **data)


if __name__=="__main__":
    main()
