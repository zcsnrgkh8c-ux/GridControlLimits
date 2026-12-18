"""Action-level logistic risk, fitted only on two retired development panels."""
import numpy as np

from .build import load, write
from .calibrate import group_weights, weighted_retain_cut
from .grids import OUT

TRAIN = ("test", "fresh")
WEIGHTS = OUT / "risk.npz"
# Output order: common violations for each constraint, then marginal thermal/sequence.
CHANNEL = (0, 1, 2, 3, 2, 3)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def features(scores, sizes, channel):
    """Only pre-action model outputs and the possible bit's information set."""
    phy = np.asarray(scores["score_physics"], float)
    a = np.clip(phy[..., channel], -3, 3)
    b = np.clip(scores["score_local"][..., channel] / 4, -3, 3)
    c = np.clip(scores["score_heads"][..., channel] / 4, -3, 3)
    power = np.arange(1, 61)[None, :, None] / 60
    size = np.asarray(sizes)[:, None, None] - 1
    u = np.clip(phy[..., 0], -3, 3)
    v = np.clip(phy[..., 1], -3, 3)
    return np.stack(np.broadcast_arrays(
        1., a, b, c, power, size, u, v, power*a, power*b, power**2,
        size*a, size*b, np.minimum(a, 0.), np.minimum(b, 0.)
    ), axis=-1)


def rows(meta):
    for g in meta["groups"]:
        for p in g["policies"]:
            yield g, p


def sizes_for(meta):
    return [len(c) for _, p in rows(meta) for c in p["cells"]]


def targets(meta, data):
    # Counterfactual labels are available exclusively during fitting and auditing.
    marginal = np.stack([
        (~data["state"][g["state_index"], c, ..., 2:]).mean(0)
        for g, p in rows(meta) for c in p["cells"]
    ])
    return np.concatenate((~data["common"], marginal), axis=-1)


def logistic(x, y, w):
    """Penalized binomial log likelihood with State-mass weights and Newton steps."""
    coef = np.zeros(x.shape[1])
    penalty = np.diag([1.e-6] + [2.] * (len(coef)-1))
    for _ in range(30):
        p = sigmoid(x @ coef)
        grad = x.T @ (w * (p-y)) + penalty @ coef
        hess = x.T @ ((w*p*(1-p))[:, None]*x) + penalty
        step = np.linalg.solve(hess, grad)
        coef -= step
        if np.max(np.abs(step)) < 1.e-7:
            break
    if not np.isfinite(coef).all():
        raise ValueError("Invalid fitted risk coefficients")
    return coef


def fit():
    train = [load(s) for s in TRAIN]
    y = np.concatenate([targets(m,d) for m,d in train])
    weight = np.concatenate([
        np.array([len(c) / len(g["policies"]) for g,p in rows(m) for c in p["cells"]])
        for m,_ in train
    ])
    coef = []
    for i,ch in enumerate(CHANNEL):
        x = np.concatenate([features(d,sizes_for(m),ch) for m,d in train])
        # Retain both sides of the boundary and avoid duplicating distant easy examples.
        mask = np.abs(x[...,1]) < 2.99
        w = np.broadcast_to(weight[:,None,None],mask.shape)[mask]
        target = y[...,i][mask]
        if not 0 < target.sum() < len(target):
            raise ValueError("Training panel lacks positive or negative outcomes")
        coef.append(logistic(x[mask], target, w))
    return np.stack(coef)


def predictions(meta, inputs, coef):
    sizes = sizes_for(meta)
    risk = np.stack([sigmoid(features(inputs,sizes,ch) @ w)
                     for ch,w in zip(CHANNEL,coef,strict=True)],axis=-1)
    if not np.isfinite(risk).all():
        raise ValueError("Invalid risk probabilities")
    # Additional conservative control. Same score scale, with an explicit risk veto.
    guard = np.where(risk[...,:4] >= .35, -1.e6, inputs["score_local"])
    return dict(risk=risk, score_guard=guard)


def train():
    if WEIGHTS.exists() or (OUT/"lock.json").exists():
        raise RuntimeError("Risk weights already fitted or frozen")
    coef = fit()
    meta, data = load("cal")
    valid = data["common"].all(-1)
    w = group_weights(meta,valid)
    scores = predictions(meta,data,coef)["score_guard"].min(-1)
    # A veto cannot be undone to meet recall.
    usable = np.where(np.isfinite(scores),scores,-1.e6)
    cut = weighted_retain_cut(usable,valid,w)
    if cut <= -1.e6:
        raise ValueError("Risk veto fails calibration")
    np.savez(WEIGHTS, coef=coef)
    stats = dict(train=list(TRAIN), groups={s:len(load(s)[0]["groups"]) for s in TRAIN},
                 guard_cut=cut,guard_recall=float(w[valid & (scores>=cut)].sum()/w[valid].sum()))
    write(OUT/"risk.json",stats)
    print(stats)


if __name__ == "__main__":
    train()
