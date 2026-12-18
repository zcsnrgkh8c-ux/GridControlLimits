"""In-memory tests for the per-constraint experiment. No training artifacts needed."""

import numpy as np
import pytest

from evals.phase_jepa import model as old
from evals.phase_jepa.data import inputs, Panel
from evals.constraint_regions.network import (
    KINDS, satisfies, loss_grad, fit, encode, forward, predict, initialize,
)
from evals.constraint_regions.train import retain_cut
from evals.constraint_regions.evaluate import counts, natural, performance
from evals.constraint_regions.dataset import geometry, PARTS
from evals.constraint_regions.circuits import CONFIG, jobs


def test_experiment_geometry_and_split():
    g = geometry()
    assert len(g)==len(set(g.values()))==16
    assert len(set.union(*PARTS.values()))==sum(map(len,PARTS.values()))
    for split,feeders in CONFIG.items():
        assert len(set(jobs(split))) == len(feeders)*16


def test_boundaries_strict_and_inclusive():
    target = np.array([[0.,0.,1.,1.], [1.,1.,0.,0.], [-.01,0.,1.,1.]])
    assert satisfies(target).tolist()==[[True,True,True,True],[True,True,False,False],
                                       [False,True,True,True]]
    assert natural("direct",target).tolist()==[True,False,False]
    assert natural("heads",target).tolist()==[True,True,False]


@pytest.mark.parametrize("kind",KINDS[2:])
def test_independent_gradient(kind):
    rng = np.random.default_rng(39)
    w = initialize(10,rng)
    args = (initialize(10,rng),rng.normal(size=(36,4)),rng.normal(size=(36,10)),
            rng.normal(size=(36,4)),kind)
    _,g,_ = loss_grad(w,*args)
    for k in w:
        v = w[k].copy()
        direction = rng.normal(size=v.shape)
        w[k] = v+1e-6*direction
        a = loss_grad(w,*args)[0]
        w[k] = v-1e-6*direction
        b = loss_grad(w,*args)[0]
        w[k] = v
        assert (a-b)/2e-6 == pytest.approx((g[k]*direction).sum(),abs=1e-6)


def test_scalar_teachers_are_separated_and_batch_order_matches():
    rng = np.random.default_rng(27)
    rng2 = np.random.default_rng(27)
    w = initialize(4,rng)
    old.initialize(4,rng2)
    np.testing.assert_array_equal(rng.integers(12,size=30),rng2.integers(12,size=30))
    h = np.zeros((6,4))
    prior = encode(w,h)
    h[:,2] = 1.3
    current = encode(w,h)
    np.testing.assert_array_equal(current[:,[0,1,3]],prior[:,[0,1,3]])
    assert not np.allclose(current[:,2],prior[:,2])


def test_only_joint_embedding_uses_teacher_and_residual_adds_current():
    rng = np.random.default_rng(22)
    w,ta,tb = [initialize(4,rng) for _ in range(3)]
    args = [rng.normal(size=(18,4)) for _ in range(3)]
    for kind in KINDS[2:]:
        a = loss_grad(w,ta,*args,kind)[0]
        b = loss_grad(w,tb,*args,kind)[0]
        assert (a!=b) == (kind=="heads_jepa")
    direct = forward(w,*args[:2],"direct")[0]
    residual = forward(w,*args[:2],"residual")[0]
    np.testing.assert_allclose(residual-direct,np.sinh(args[0]))


def test_inference_never_needs_future_or_identity():
    before = [dict(p=250.,q=90.,head_v=1.,vabc=[v,1.,.998],line_pct=30,
                   unbalance_pct=1.8,vmin=.96,vmax=1.04) for v in (.95,.98,.99)]
    inp = inputs(("ieee34","830",.6,160),before,"us_ansi_c84_1",powers=(100,200,300))
    p = Panel(inp,inp.current.copy(),np.ones(inp.voltage.shape,dtype=bool))
    t = old.prepare([p])
    w,_ = fit(t,7,"heads_jepa",steps=4)
    w.update(mean=t.mean,sd=t.sd)
    base = predict(w,inp,"heads_jepa")
    p.future[:] = -9
    p.allowed[:] = False
    inp.ident = ("other","other",0,0)
    np.testing.assert_array_equal(base,predict(w,inp,"heads_jepa"))


def test_cutoff_handles_ties_and_does_not_use_negative_scores():
    scores = np.arange(46,dtype=float)
    good = scores<40
    assert retain_cut(scores,good)==2
    scores[~good]=-500
    scores[:3]=1
    assert retain_cut(scores,good)==1
    with pytest.raises(ValueError):
        retain_cut(scores,np.zeros_like(good))


def test_error_metrics_distinguish_all_rejected_and_false_admits():
    actual = np.array([True,True,True,False,False])
    pred = np.array([True,False,True,True,False])
    c = counts(actual,pred)
    assert (c["fp"],c["fn"],c["tp"],c["tn"])==(1,1,2,1)
    assert c["wrong_share"]==pytest.approx(100/3)
    assert c["error"]==40 and c["false_accept"]==50
    no_selection=counts(actual,np.zeros_like(actual))
    assert no_selection["wrong_share"] is None and no_selection["miss"]==100


def test_empty_sets_and_forced_first_choice():
    y=np.array([[[0,0,0],[1,0,0]],[[1,1,1],[0,0,1]]],dtype=bool)
    score=np.array([[[0,0,0],[1,0,0]],[[0,1,0],[0,0,1]]])
    pred=score>=0
    info=performance(y,pred,score,[dict(start=0,stop=2)])
    assert (info["empty"],info["unsafe_empty"])==(1,1)
    assert (info["hard"],info["top1"])==(1,1)
    assert info["covered_with_invalid"]==2
