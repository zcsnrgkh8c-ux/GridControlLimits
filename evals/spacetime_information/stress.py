"""Post-hoc checks: future-control forks, noise thresholds, longer leads."""
from itertools import product
import numpy as np
from evals.validity_information.config import decide, EPS, SEED
from .prepare import OUT, get, save, table
from .frontier import anchors, margin, solve


def fork(x, p, row):
    if not row["event"] or row["kind"] != "wrong":
        return None
    j = row["event"]-1
    hour = row["first"]+j
    y = x[hour-1, p["site"], :3]
    rng = np.random.default_rng([SEED, 0, int(row["net"].split("_T")[1]), row["first"]-1])
    readings = x[row["first"]-1:hour, p["site"], :3]+rng.uniform(-EPS, EPS, (j+1, 3))
    actions = [decide(v, p) for v in readings]
    assert actions == row["actions"][:j+1]
    assert all(row["feasible"][k][a] for k, a in enumerate(actions[:-1]))
    good = row["feasible"][j]
    assert not good[actions[-1]]
    # Strict interior witnesses suffice. A failed search proves nothing.
    for delta in product((0., -.99, .99), repeat=3):
        other = y+EPS*np.array(delta)
        alt = decide(other, p)
        if good[alt]:
            return dict(net=row["net"], style=p["style"], start=row["first"], target=hour,
                        common_until=hour-1, truth=y.tolist(), failed=readings[-1].tolist(),
                        safe=other.tolist(), failed_phase=actions[-1], safe_phase=alt,
                        feasible=good, previous_actions=actions[:-1])
    return None


def check(p, x, rows, first, H):
    t = anchors(rows, first)
    pos, neg = t[t[:,1]==1, 0], t[t[:,1]==0, 0]
    a, b = np.repeat(pos, len(neg)), np.tile(neg, len(pos))
    if not len(a):
        return []
    ids = p["branches"]
    fixed = ids.index(p["fixed"])
    gaps = [margin(x, a-d, b-d, p["site"], ids) for d in range(1, H+4)]
    out = []
    for L in range(1, 5):
        base, extra = [], []
        for h in range(1, H+1):
            v, i, z, src, loc = [np.maximum.reduce(m) for m in zip(*gaps[h-1:h-1+L])]
            base.append(v>1)
            extra.append(np.maximum(i,z)>1)
            best = solve(np.concatenate(base), np.concatenate(extra), ids)
            for scope, keep in (("total", a>=0), ("cross", a//24!=b//24)):
                u = keep & (v<=1)
                rec = dict(net=p["name"], style=p["style"], first=first, H=H, L=L, h=h,
                           scope=scope, cases=len(pos), pairs=int(keep.sum()), baseline=int(u.sum()),
                           residual=int((u & (i[:,fixed]<=1)).sum()),
                           cumulative_n=None if scope=="cross" or best is None else len(best))
                for name, channel in (("amp", i[:,fixed]), ("source",src), ("all_i",i.max(1)),
                                      ("all_iz",np.maximum(i,z).max(1))):
                    rec[name] = float(channel[u].min()) if u.any() else None
                out.append(rec)
    return out


def main():
    cache = np.load(OUT/"signals.npz")
    forks, bounds = [], []
    for p in get("plans"):
        rows = [q for q in get("windows") if q["net"]==p["name"] and q["style"]==p["style"]][2:]
        x = cache[p["name"]]
        for row in rows:
            w = fork(x,p,row)
            if w:
                forks.append(w)
        for first, H in ((7,3), (10,6)):
            bounds.extend(check(p,x,rows,first,H))
    save("forks", forks)
    table("thresholds", bounds)
    print(forks)


if __name__ == "__main__":
    main()
