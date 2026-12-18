"""Reproduce the 13 encounters and commission disjoint networks."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from evals.validity_information.config import (load, PAST, read_data, model, Tube, E,
    EPS, KAPPA, STYLES, SEED, split)
from evals.validity_information.design import commission
from evals.validity_information.replay import dynamic_truth, run_window
from evals.validity_information.cases import histories, true_readings

OUT = Path(__file__).resolve().parents[2]/"outputs"/"information-20261218-spacetime"
OLD = "outputs/information-20261218-validity"
RAD = np.array([EPS]*3+[1.]*3+[.0002])


def save(name, data):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/(name+".json")).write_text(json.dumps(data, allow_nan=False, indent=1), encoding="utf8")


def table(name, rows):
    with (OUT/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def get(name):
    return json.loads((OUT/(name+".json")).read_bytes())


def networks():
    old = {q["net"] for q in load("histories")}
    seen = PAST | {q["name"] for q in load("plans")}
    nets, _ = read_data("Rural")
    new = [n for n in nets if n.label not in seen and 10 <= n.has_load.sum() <= 50]
    assert len(new) == 8
    return [n for n in nets if n.label in old], new


def negative(v):
    a = np.exp(2j*np.pi/3)
    return abs(v @ np.array([1, a**2, a]))/(3*E)


def signals(net):
    c = model(net)
    f = Tube(c)
    s = f.demand()
    line = np.r_[np.zeros(48), np.linspace(0, KAPPA, len(s)-48)]
    r = c.zh.real-c.src_z.real*np.tile(np.eye(3), (len(net.buses), len(c.active)))
    u = c.e
    for _ in range(120):
        i = np.conj(s/u)
        v = f.e-i@c.zh.T-line[:, None]*(i@r.T)
        if abs(v[:, f.cols]-u).max() < 1.e-10:
            break
        u = v[:, f.cols]
    else:
        raise ArithmeticError("voltage iteration")
    if not abs(s-v[:, f.cols]*i.conj()).max() < 1.e-5:
        raise ArithmeticError("load mismatch")
    v = v.reshape(len(s), -1, 3)
    amps = np.einsum("hkp,jk->hjp", i.reshape(len(s), -1, 3), c.a)
    return np.concatenate((abs(v)/E, abs(amps), negative(v)[..., None]), axis=2)


def branches(net):
    return np.flatnonzero(np.any(net.z != 0, axis=1) & (np.arange(len(net.parent)) != 0))


def main():
    manifest = load("sha256")
    for stem in ("histories", "plans", "replay"):
        rel = f"{OLD}/{stem}.json"
        assert hashlib.sha256((OUT.parents[1]/rel).read_bytes()).hexdigest() == manifest[rel]
    h = histories(load("replay"), load("plans"))
    assert h == load("histories") and len(h) == 13
    old, new = networks()
    cache, plans, windows = {}, [], []
    for net in old+new:
        name = net.label
        x = cache[name] = signals(net)
        if name in {n.label for n in old}:
            for row in load("replay"):
                if row["net"] == name:
                    p = next(p for p in load("plans") if p["name"] == name and p["style"] == row["style"])
                    np.testing.assert_allclose(x[row["first"]-1:row["last"], p["site"], :3],
                                               true_readings(row), rtol=0, atol=1.e-10)
            continue
        ids = branches(net)
        fixed = int(ids[x[:48, ids, 3:6].max((0, 2)).argmax()])
        start, wins = split(name)
        for style in STYLES:
            p = commission(net, style)
            p.update(fixed=fixed, fixed_bus=net.buses[fixed], branches=ids.tolist())
            plans.append(p)
            dyn = dynamic_truth(net, p, np.linspace(0, KAPPA, len(x)-start), start)
            np.testing.assert_allclose(x[start:, p["site"], :3], dyn[0][start:], rtol=0, atol=1.e-10)
            for a, b in wins:
                rng = np.random.default_rng([SEED, 0, int(name.split("_T")[1]), a])
                row = run_window(p, a, b, *dyn, rng.uniform(-EPS, EPS, (b-a, 3)))
                row["feasible"] = dyn[1][a:b].astype(int).tolist()
                windows.append(row)
            print(name, style, [q["event"] for q in windows[-5:]], flush=True)
    save("plans", plans)
    save("windows", windows)
    np.savez_compressed(OUT/"signals.npz", **cache)


if __name__ == "__main__":
    main()
