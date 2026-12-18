"""Frozen history matching. No test labels are passed to predict()."""
import numpy as np
from .frontier import anchors
from .prepare import get, save, table, OUT, RAD

MODES = ("V", "VZ", "VI", "VIZ", "VS", "Vlocal")


def readings(data, p, mode):
    v, fixed = data[:, p["site"]], data[:, p["fixed"]]
    extra = {"V": v[:, :0], "VZ": fixed[:, 6:], "VI": fixed[:, 3:6],
             "VIZ": fixed[:, 3:], "VS": data[:, 0, 3:6], "Vlocal": v[:, 6:]}
    return np.column_stack((v[:, :3], extra[mode]))


def blocks(data, times, L):
    ix = times[:, None]-np.arange(L-1, -1, -1)
    if len(times) and (ix.min() < 0 or (ix//24 != times[:, None]//24).any()):
        raise ValueError("incomplete history")
    return data[ix].reshape(len(times), L*data.shape[1])


def predict(ref, labels, current):
    ref = np.asarray(ref, dtype=float)
    current = np.asarray(current, dtype=float)
    d = abs(current[:, None]-ref[None]).max(2)
    def nearest(k):
        return np.min(d[:, labels==k], axis=1, initial=np.inf)
    n = nearest(0)
    # Additional one-class baseline: leave-one-out distances on negatives.
    safe = ref[labels==0]
    q = np.inf
    if len(safe)>1:
        cross = abs(safe[:, None]-safe[None]).max(2)
        np.fill_diagonal(cross, np.inf)
        q = np.quantile(cross.min(1), .90)
    return {"nearest": nearest(1)<n, "novelty": n>q}


def main():
    cache = np.load(OUT/"signals.npz")
    records, detail = [], []
    windows = get("windows")
    for p in get("plans"):
        name, style = p["name"], p["style"]
        rows = [r for r in windows if (r["net"], r["style"]) == (name, style)]
        train, test = anchors(rows[:2]), anchors(rows[2:])
        x = cache[name]/RAD
        for seed in range(20):
            rng = np.random.default_rng([2026121808, int(name.split("_T")[1]), seed])
            observed = x+rng.uniform(-1., 1., x.shape)
            for mode in MODES:
                y = readings(observed, p, mode)
                for L in range(1, 5):
                    for h in range(1, 4):
                        ref = blocks(y, train[:, 0]-h, L)
                        obs = blocks(y, test[:, 0]-h, L)
                        for method, flags in predict(ref, train[:, 1], obs).items():
                            pos = test[:, 1].astype(bool)
                            records.append(dict(net=name, style=style, mode=mode, seed=seed,
                                method=method, L=L, h=h, ref_pos=int(train[:, 1].sum()),
                                pos=int(pos.sum()), neg=int((~pos).sum()), tp=int(flags[pos].sum()),
                                fp=int(flags[~pos].sum())))
                            if seed == 0:
                                detail.append(dict(**records[-1], target=(test[:,0]+1).tolist(),
                                                   actual=test[:,1].tolist(), flagged=flags.astype(int).tolist()))
    table("forecast", records)
    save("predictions", detail)
    sums = {}
    for r in records:
        key = tuple(r[k] for k in ("mode","method","L","h","seed"))
        sums.setdefault(key, np.zeros(4, dtype=int))
        sums[key] += [r[k] for k in ("pos","neg","tp","fp")]
    report = [dict(mode=k[0], method=k[1], L=k[2], h=k[3], seed=k[4],
                   **dict(zip(("pos","neg","tp","fp"), v.tolist()))) for k,v in sums.items()]
    table("scores", report)
    save("scores", report)


if __name__ == "__main__":
    main()
