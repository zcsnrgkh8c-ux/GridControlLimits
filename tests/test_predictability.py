import numpy as np
import pytest
from evals.predictability.outcomes import actions, SAFE, FAIL, BOTH, EMPTY, outcome
from evals.predictability.study import nearest, thresholds, classify, histories, targets, count
from evals.predictability.continuous import root_bound


def box(*rects):
    return dict(default=0,triggers=list(rects))


def test_closed_contact():
    p = box([0,0,0,1,1,1])
    assert set(actions([2,0,0],p,1))=={0,1}
    assert set(actions([0,0,0],p,1))=={1}
    assert set(actions([1,0,0],p,0))=={1}


def test_union_not_single_box():
    p = box([-.5,0,0,.5,1,1],[.5,0,0,.5,1,1])
    assert set(actions([0,0,0],p,1))=={1}


def test_hole_even_when_corners_covered():
    p = box([-.75,0,0,.25,1,1],[.75,0,0,.25,1,1])
    assert set(actions([0,0,0],p,1))=={0,1}


def test_same_action_outcomes():
    p = box([0,0,0,1,1,1])
    assert outcome(np.array([1.,0,0]),p,[0,0],.1)==FAIL
    assert outcome(np.array([1.,0,0]),p,[1,1],.1)==SAFE
    assert outcome(np.array([1.,0,0]),p,[1,0],.1)==BOTH


def test_unsupported_is_neither():
    result = thresholds(np.array([[False,False]]),np.zeros((2,2)))
    assert classify(result,5.).item()==EMPTY
    r = count(np.array([0,3,1,2]),np.array([False,True,False,True]))
    assert r["false_safe"]==r["false_fail"]==r["empty"]==r["mixed"]==1


def test_distance_formula_against_enumeration():
    rng = np.random.default_rng(99)
    for _ in range(100):
        codes = rng.integers(1,4,15)
        d = rng.random((9,15))
        match = rng.random((8,9))<.15
        threshold = thresholds(match,nearest(d,codes))
        for R in [0.,.1,.3,1.]:
            want = [np.bitwise_or.reduce(codes[(d[m]<=R).any(0)],initial=0) for m in match]
            np.testing.assert_equal(classify(threshold,R),want)


def test_no_target_read():
    fake = np.zeros((168,19))
    t = np.array([100])
    ref = np.array([4,6])
    u = histories(fake,fake,t,ref,4,4)
    fake[101:] = 99
    np.testing.assert_equal(u,histories(fake,fake,t,ref,4,4))
    fake[98,18] = 2
    assert histories(fake,fake,t,ref,4,2).all()
    assert not histories(fake,fake,t,ref,4,4).any()


@pytest.mark.parametrize("net,n", [("Rural_T1",54),("Urban_T1",6)])
def test_split(net,n):
    t,ref,cut = targets(net)
    assert len(t)==n and max(ref)<cut<=min(t)-3
    assert all((j-3)//24==(j+3)//24 for j in t)


def test_scalar_certificate():
    a = np.array([.01,2.])
    b = np.array([.1,.1])
    m = np.ones(2)
    u = root_bound(a,b,m)
    assert np.isinf(u[1])
    assert u[0]*(1-u[0]) > a[0]+b[0]*u[0]


def test_invalid_radius():
    with pytest.raises(ValueError):
        classify(np.zeros((2,2)),-1.)
    with pytest.raises(ValueError):
        actions([0,0,0],box(),-1.)
