from itertools import combinations
import numpy as np
import pytest
from evals.margin_information.feeders import EMF
from evals.spacetime_information.prepare import negative, E, RAD
from evals.spacetime_information.frontier import anchors, margin, solve
from evals.spacetime_information.predict import blocks, predict
from evals.spacetime_information.stress import fork


def brute(a, b):
    for n in range(b.shape[1]+1):
        for S in combinations(range(b.shape[1]), n):
            if (a | b[:, S].any(1)).all():
                return n


def test_sequence():
    assert negative(EMF) < 1.e-14
    assert negative(EMF.conj()) == pytest.approx(1)
    assert negative(EMF+0.02*EMF.conj()+E*.04j) == pytest.approx(.02)


def test_boxes_touch():
    x = np.zeros((2, 3, 7))
    x[1] = 2*RAD
    v, i, z, src, local = margin(x, [0], [1], 0, [1, 2])
    assert not any((m>1).any() for m in (v, i, z, src, local))
    assert solve(v>1, i>1, [1, 2]) is None


def test_exhaustive():
    rng = np.random.default_rng(2026)
    for _ in range(300):
        a = rng.random(15)<.3
        b = rng.random((15, 7))<rng.uniform()
        ids = np.arange(7)+12
        best = solve(a, b, ids)
        assert (None if best is None else len(best)) == brute(a,b)
        if best is not None:
            assert (a | b[:, [k-12 for k in best]].any(1)).all()


def test_single_class():
    assert solve(np.zeros(0, bool), np.zeros((0, 2), bool), [1,2]) is None
    assert solve(np.ones(2, bool), np.zeros((2, 2), bool), [1,2]) == []


def test_no_post_event():
    a = anchors([dict(first=97, n=24, event=8), dict(first=121, n=24, event=2),
                 dict(first=145, n=24, event=None)])
    assert len(a)==20 and a[:2].tolist()==[[102,0], [103,1]]
    assert a[-1].tolist()==[167,0]


def test_prefix():
    x = np.arange(168)[:,None]
    t = np.array([102])-3
    y = blocks(x, t, 4)
    x[100:] = -100
    assert y.tolist()==[[96,97,98,99]]
    np.testing.assert_equal(y, blocks(x, t, 4))
    with pytest.raises(ValueError):
        blocks(x, np.array([97]), 4)


def test_negative_fallback_and_tie():
    ref = np.array([[1], [3]])
    labels = np.array([0,1])
    assert predict(ref, labels, np.array([[2],[4]]))["nearest"].tolist()==[False,True]
    assert not predict(ref, labels*0, np.array([[4]]))["nearest"][0]


def test_future_sensor_fork():
    # identical past, observed B at target fails, alternative A at target succeeds
    p = dict(site=0, style="head", default=1, triggers=[[1,1,1,.00001,.00001,.00001]])
    r = dict(net="Rural_T10",first=97,event=2,kind="wrong",actions=[1,1],feasible=[[1,1],[1,0]])
    w = fork(np.ones((168,1,7)), p, r)
    assert w["common_until"]==97 and w["target"]==98 and w["safe_phase"]==0


def test_quantifier_order():
    # Both individual leads can be solved with one site, their union cannot.
    b = np.eye(2, dtype=bool)
    assert all(len(solve(np.array([False]), b[i:i+1], [2,3]))==1 for i in range(2))
    assert solve(np.zeros(2, bool), b, [2,3])==[2,3]
