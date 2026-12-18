"""Exact library separability. All indices into signals are zero based."""
import numpy as np
from evals.margin_information.frontier import hit, mask
from .prepare import get, load, save, table, networks, branches, OUT, RAD


def anchors(rows, first=7):
    # Match failure at e against no failure through e. No post-event negatives.
    if first < 2:
        raise ValueError("must leave a pre-event sample")
    result = []
    for r in rows:
        stop = r["event"] or r["n"]
        for j in range(first, stop+1):
            result.append((r["first"]+j-2, int(j == r["event"])))
    return np.asarray(result, dtype=int).reshape(-1, 2)


def solve(base, extra, ids):
    if not len(base):
        return None  # single class, not evidence of a guarantee
    req = sorted({mask(row) for row in extra[~base]})
    best = hit(req)
    return None if best is None else [int(ids[k]) for k in best]


def margin(x, a, b, site, ids):
    delta = abs(x[a]-x[b])/(2*RAD)
    return (delta[:, site, :3].max(1), delta[:, ids, 3:6].max(2),
            delta[:, ids, 6], delta[:, 0, 3:6].max(1), delta[:, site, 6])


def encounter(nets, cache):
    by_name = {n.label:n for n in nets}
    results = []
    for k, r in enumerate(load("histories"), 1):
        name, style = r["net"], r["style"]
        net = by_name[name]
        p = next(q for q in load("plans") if q["name"] == name and q["style"] == style)
        ids = branches(net)
        x = cache[name]
        t = np.arange(r["prefix"]-1, -1, -1)
        v, i, z, src, loc = margin(x, r["left"]-1+t, r["right"]-1+t, p["site"], ids)
        assert v.max() < 1 and abs(v.max()*RAD[0]-r["half_gap"]) < 1.e-10
        fixed = x[:48, ids, 3:6].max((0, 2)).argmax()
        for L in range(1, len(t)+1):
            row = {key:r[key] for key in ("net","style","left","right","prefix","lead","kind")}
            row.update(pair=k, L=L, voltage=float(v[:L].max()), source=float(src[:L].max()),
                       local_neg=float(loc[:L].max()), fixed=int(ids[fixed]),
                       fixed_i=float(i[:L, fixed].max()), fixed_z=float(z[:L, fixed].max()))
            for label, m in (("i", i), ("z", z), ("both", np.maximum(i, z))):
                best = m[:L].max(0)
                row[label] = float(best.max())
                row[label+"_bus"] = net.buses[ids[best.argmax()]]
                row[label+"_sites"] = " ".join(map(str, ids[best>1]))
            results.append(row)
    table("encounters", results)
    save("encounters", results)


def analyze(p, x, rows, sample):
    ids = np.array(p["branches"])
    anchors_ = anchors(rows)
    pos = anchors_[anchors_[:, 1]==1, 0]
    neg = anchors_[anchors_[:, 1]==0, 0]
    a, b = np.repeat(pos, len(neg)), np.tile(neg, len(pos))
    if not len(a):
        return [], []
    gaps = [margin(x, a-d, b-d, p["site"], ids) for d in range(1, 7)]
    fixed = list(ids).index(p["fixed"])
    results, witnesses = [], []
    for L in range(1, 5):
        for scale in (.5, 1., 2., 5.):
            stack = {}
            for h in range(1, 4):
                v, i, z, src, loc = [np.maximum.reduce(m) for m in zip(*gaps[h-1:h-1+L])]
                base = v>1
                for mode, g in (("I", i), ("Z", z), ("IZ", np.maximum(i, z))):
                    extra = g>scale
                    stack.setdefault(mode, []).append((base, extra))
                    full, union = [np.concatenate(q) for q in zip(*stack[mode])]
                    for policy, u, w in (("exact", base, extra), ("through", full, union)):
                        best = solve(u, w, ids)
                        left = ~u & ~w.any(1)
                        rec = dict(net=p["name"], style=p["style"], sample=sample,
                                   scale=scale, mode=mode, policy=policy, L=L, h=h,
                                   pos=len(pos), neg=len(neg), pairs=len(u),
                                   baseline=int((~u).sum()), fixed=int((~u & ~w[:, fixed]).sum()),
                                   impossible=int(left.sum()), n=None if best is None else len(best),
                                   placement=best)
                        if policy == "exact":
                            rec.update(source=int((~u & (src<=scale)).sum()),
                                       local_neg=int((~u & (loc<=scale)).sum()))
                            if scale == 1 and mode == "IZ":
                                for j in np.flatnonzero(~u):
                                    witnesses.append(dict(net=p["name"], style=p["style"], sample=sample,
                                        L=L, h=h, event=int(a[j]+1), clean=int(b[j]+1),
                                        base=float(v[j]), best_i=float(i[j].max()), best_z=float(z[j].max()),
                                        fixed=float(g[j, fixed]), sites=" ".join(map(str, ids[extra[j]]))))
                        else:
                            rec.update(source=None, local_neg=None)
                        results.append(rec)
    return results, witnesses


def main():
    old, new = networks()
    cache = np.load(OUT/"signals.npz")
    encounter(old, cache)
    all_rows, pairs, counts = [], [], []
    for p in get("plans"):
        rows = [r for r in get("windows") if (r["net"], r["style"]) == (p["name"], p["style"])]
        for sample, subset in (("test", rows[2:]), ("all5", rows)):
            t = anchors(subset)
            counts.append(dict(net=p["name"], style=p["style"], sample=sample,
                               events=sum(bool(r["event"]) for r in subset), pos=int(t[:,1].sum()),
                               neg=int((t[:,1]==0).sum()), site=p["site_bus"], fixed=p["fixed_bus"]))
            stats, extra = analyze(p, cache[p["name"]], subset, sample)
            all_rows.extend(stats)
            pairs.extend(extra)
    table("counts", counts)
    table("conflicts", pairs)
    table("frontier", all_rows)
    save("frontier", all_rows)
    print(len(all_rows), len(pairs))


if __name__ == "__main__":
    main()
