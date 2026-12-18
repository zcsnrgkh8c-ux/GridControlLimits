"""Independent raw-observation and power-flow regressions."""
from itertools import combinations
import numpy as np
import pytest

from evals.cut_information.model import Pairs, bits, reference_limit, representatives
from evals.cut_information.study import (explicit_pair, gap_cost, local, shared,
                                         triangle, exhaustive_projection)


def raw_cost(y, decisions, eps, upper):
    # One three-phase reading per edge/node. Unequal commands cannot share a reading.
    a,b=np.where(np.triu(decisions[:,None]!=decisions[None,:]))
    split=abs(y[a]-y[b]).max(2)>2*eps
    for n in range(upper+1):
        for cols in combinations(range(split.shape[1]),n):
            if split[:,list(cols)].any(1).all():
                return n
    return None


def test_source_phasors_same_and_commands_opposite():
    z=explicit_pair()
    np.testing.assert_allclose(z[0]["source_real_imag"],z[1]["source_real_imag"],atol=1e-10,rtol=0)
    assert [[a["passed"] for a in t["actions"]] for t in z]==[[True,False],[False,True]]
    assert triangle()["minimum"]==2 and triangle()["packing"]==1


@pytest.mark.parametrize("k",[1,2,3,4])
def test_all_placements_and_all_independent_actions(k):
    net=Pairs(k,2+3*k,"binary",.08)
    x=bits(k)
    v,i,_=net.grid.solve(net.loads(x))
    assert raw_cost(abs(i),np.arange(len(x)),1,k)==k
    for a in x:
        v,i,_=net.grid.solve(net.loads(x,a))
        np.testing.assert_array_equal(net.grid.safe(v,i),(x==a).all(1))


@pytest.mark.parametrize("k",[1,3,5,7])
def test_all_shared_states_and_voltage_cover(k):
    net=Pairs(k)
    f=net.grid
    f.limit[1]=reference_limit()
    x=bits(k)
    decision=2*x.sum(1)>k
    v,i,_=f.solve(net.loads(x))
    assert abs(i[:,0]-i[0,0]).max()<1.e-8
    for a in (0,1):
        w,j,_=f.solve(net.loads(x,a))
        np.testing.assert_array_equal(f.safe(w,j),decision==a)
    for g in range(1,k+1,2):
        keep=abs(2*x.sum(1)-k)>=g
        cost=gap_cost(k,g)
        assert len(exhaustive_projection(x[keep],decision[keep]))==cost
        if k<=5:
            assert raw_cost(abs(v[keep])/230,decision[keep],.002,k)==cost
            assert raw_cost(abs(i[keep]),decision[keep],1,k)==cost


@pytest.mark.parametrize("shape",["star","binary","spine"])
def test_positive_background_and_cut_paths(shape):
    for n in (33,65,129):
        row=local(3,n,shape,.08)
        assert row["sites"]==3 and row["source_span_A"]<1e-8
        assert len({e for path in row["paths"] for e in path})==6


def test_current_resolution_and_wide_physical_failure():
    assert shared(15)["amp_lb_A"]>1>shared(17)["amp_half_A"]
    r=shared(63)
    assert r["current_sites"] is None and r["voltage_sites"]==63
    assert r["high_corner_pass"]==[True,False,False]
    assert next(d["g"] for d in r["gaps"] if d["wide_feasible"])==31
    g=r["gaps"][21]
    assert g["g"]==43 and g["meters"]==21 and g["wide_margin_lb_A"]>.035
    assert r["box_margin_A"]>.002


def test_even_tie_and_reject_illegal_commands():
    net=Pairs(2)
    f=net.grid
    x=representatives(2)[1:2]
    for a in (0,1):
        _,i,_=f.solve(net.loads(x,a))
        assert abs(abs(i[0,1,a])-reference_limit())<1e-10
    with pytest.raises(ValueError):
        net.loads(x,[[0,1]])
    with pytest.raises(ValueError):
        gap_cost(7,2)
    with pytest.raises(ValueError):
        Pairs(3,8)


def test_current_aliasing_is_robust_to_limited_asymmetry():
    r=local(4,65,"binary",.08,.5)
    assert 0<r["source_magnitude_half_A"]<1 and r["sites"] is None
