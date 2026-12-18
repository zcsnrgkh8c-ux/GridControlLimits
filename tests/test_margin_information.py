"""Exact brute checks on small random problems and on a tiny neutral-return tree."""
from itertools import combinations
import numpy as np
import pytest

from evals.margin_information.frontier import trace,cost_at,first_failure,conflicts
from evals.margin_information.feeders import Feeder,Circuit,E
from evals.margin_information.growth import now


def brute(fail,y,eps,p):
    safe=fail>p
    assert safe.any(1).all()
    for n in range(y.shape[1]+1):
        for idx in combinations(range(y.shape[1]),n):
            good=True
            for a,b in combinations(range(len(fail)),2):
                if (safe[a]&safe[b]).any():
                    continue
                if (np.abs(y[a,list(idx)]-y[b,list(idx)])<=2*eps).all():
                    good=False
                    break
            if good:
                return n
    return None


@pytest.mark.parametrize("seed",range(8))
def test_every_power_and_sensor_subset(seed):
    rng=np.random.default_rng(seed)
    for _ in range(12):
        f=rng.integers(1,21,(7,2))
        y=rng.integers(0,8,(7,5,3)).astype(float)
        eps=rng.choice([0.,1.5,2.,3.])
        r=trace(f,y,eps)
        for p in range(conflicts(f)[0]):
            cost=cost_at(r,p)
            assert cost==brute(f,y,eps,p)
            direct=now(f-p,y,eps)[0]
            assert direct==("blind" if cost is None else cost)


def test_closed_noise_contact_and_physical_failure_are_distinct():
    f=np.array([[4,9],[8,3]])
    y=np.zeros((2,1,3))
    y[1,0,0]=2.
    assert cost_at(trace(f,y,1.),4) is None
    assert cost_at(trace(f,y,.999),4)==1
    assert cost_at(trace(f,y,1.),3)==0
    assert now(f-8,y,1.)[0]=="physical"
    assert conflicts(f)[0]==8
    with pytest.raises(ValueError):
        first_failure(np.array([.9999999]),np.array([1.0000001]))


def test_four_wire_neutral_and_power_direction():
    p=np.zeros((1,3,3),complex)
    p[0,2,0]=4600
    z=np.zeros((3,4),complex)
    z[1]=.06+.015j
    z[2]=.04+.01j
    net=Feeder("test",100.,["a","b","c"],[-1,0,1],z,p,1,np.array([False,False,True]),0)
    c=Circuit(net)
    v,i=c.solve(p)
    total=c.src_z+.2+.05j
    # Single-phase two-wire exact AC current obtained from quadratic equation.
    b=E**2-2*total.real*4600
    expected=np.sqrt(2*4600**2/(b+np.sqrt(b*b-4*abs(total)**2*4600**2)))
    np.testing.assert_allclose(i[0,:,0],expected,atol=1e-7)
    assert v[0,2,0]<v[0,1,0] and v[0,2,1]>1.
    assert np.all(i[0,:,1:]==0)


def test_adding_an_equal_sensor_does_not_change_information():
    y=np.array([[[1.,0,1]],[[0.,0,1]],[[0.,0,0]]])
    f=np.array([[5,2],[3,6],[7,7]])
    for err in [.01,.5]:
        orig=trace(f,y,err)
        clone=trace(f,np.repeat(y,3,axis=1),err)
        for p in range(5):
            assert cost_at(orig,p)==cost_at(clone,p)
