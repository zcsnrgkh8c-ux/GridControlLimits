"""Data-free regression tests for the offline transfer experiment."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from evals.phase_jepa.calibrate import calibration_sources, cut_by_balanced_accuracy
from evals.phase_jepa.data import FEEDERS, Panel, inputs, cells_for
from evals.phase_jepa.evaluate import equal_size_set, requests
from evals.phase_jepa.model import ALIGN, fit, initialize, loss_grad, predict, prepare
from evals.phase_jepa.train import EXTERNAL, FOLDS, fold_train


def fixture():
    before = [dict(vmin=.952,vmax=1.042,unbalance_pct=2.1,line_pct=65,p=100,q=20,head_v=1.01,
                   vabc=[v,1.0,1.015]) for v in (.956,.984,.992)]
    inp = inputs(("ieee13","not_a_feature",.7,125),before,"us_ansi_c84_1",powers=(50,100,150))
    y = np.broadcast_to([True,False,True],inp.x.shape[:-1]).copy()
    return Panel(inp,inp.current*.98,y)


@pytest.mark.parametrize("align",[0.,ALIGN])
def test_manual_gradient(align):
    rng = np.random.default_rng(6)
    w = initialize(7,rng)
    args = (initialize(7,rng),rng.normal(size=(24,4)),rng.normal(size=(24,7)),
            rng.normal(size=(24,4)),rng.integers(0,2,(8,3)).astype(float),align)
    _,g,_ = loss_grad(w,*args)
    for k,v in list(w.items()):
        d = rng.normal(size=v.shape)
        w[k] = v + 1e-6*d
        up = loss_grad(w,*args)[0]
        w[k] = v - 1e-6*d
        down = loss_grad(w,*args)[0]
        w[k] = v
        assert (up-down)/2e-6 == pytest.approx(np.sum(d*g[k]),abs=1e-6)


def test_can_only_see_observations():
    p = fixture()
    assert p.inp.cells == ((0,), (1,2))
    t = prepare([p])
    w,_ = fit(t,7,ALIGN,steps=6)
    w.update(mean=t.mean,sd=t.sd)
    old = predict(w,p.inp)
    p.future[:] = 9
    p.allowed[:] = False
    p.inp.ident = ("other","other",1,1)
    np.testing.assert_array_equal(predict(w,p.inp),old)
    assert old.shape==(2,3,3)


def test_control_never_uses_after_margins_but_joint_embedding_does():
    p = fixture()
    d = prepare([p])
    a,_ = fit(d,7,0.,steps=3)
    b,_ = fit(d,7,ALIGN,steps=3)
    d.target *= -1
    c,_ = fit(d,7,0.,steps=3)
    e,_ = fit(d,7,ALIGN,steps=3)
    for k in a:
        np.testing.assert_array_equal(a[k],c[k])
    assert not np.allclose(b["p"],e["p"])


def test_identical_head_and_equal_voltage_no_artificial_split():
    same = dict(p=100,q=90,head_v=1,vabc=[1.01,1,.99])
    assert cells_for([same]*3)==((0,1,2),)


def test_disjoint_training_and_calibration_sources():
    fake = [SimpleNamespace(inp=SimpleNamespace(ident=(f,))) for f in (*FEEDERS,"tree416","fork10")]
    for held in FOLDS:
        sources = {p.inp.ident[0] for p in fold_train(fake,held)}
        assert sources==set(FEEDERS)-{held}
        for validation,training in calibration_sources(held).items():
            assert set(training)==sources-{validation}
            assert validation in sources
            assert held not in training and validation not in training
    assert len(calibration_sources(EXTERNAL))==4


def test_whole_request_requires_all_packets_and_ties_choose_a():
    y = np.array([[[1,0,0],[0,1,0]],[[0,1,0],[0,1,0]]],dtype=bool)
    score = np.array([[[1,1,1],[0,2,0]],[[2,1,0],[0,1,0]]])
    assert requests(y,score)[0].tolist()==[False,True]
    assert requests(y,score)[1][0,0]==0


def test_matched_sizes_and_tie_order():
    q = np.ones((4,3))
    m = np.arange(3)[None,:] < np.arange(4)[:,None]
    np.testing.assert_array_equal(equal_size_set(q,m[:,::-1]),m)


def test_equal_scores_cannot_be_separated_by_cutoff():
    score = np.array([1.,1.,0.,-1.])
    y = np.array([True,False,True,False])
    cut,quality = cut_by_balanced_accuracy([(score,y)])
    assert cut==0 and quality==pytest.approx(.75)
