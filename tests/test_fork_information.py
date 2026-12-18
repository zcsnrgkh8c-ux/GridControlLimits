from itertools import combinations
import json
import numpy as np
import pytest
from evals.fork_information.network import (E,ERR,POINTS,apply,flow,loads,continuous,
                                            discrete,crossing,gap,safe)
from evals.fork_information.certificates import (witnesses,analog,one_bit,min_bits,
                                                check_code,brute_analog,thresholds)
from evals.fork_information.rational import certify
from evals.fork_information.extension import branch_gap,depth_two


def test_triple_ambiguity_despite_pairwise_compatibility():
    allowed=~np.eye(3,dtype=bool)
    assert witnesses(allowed)==[[0,1,2]]
    assert min_bits(allowed,np.eye(3),.5)==(None,[])
    assert min_bits(allowed,np.eye(3),.499)[0]==1


def test_same_coordinate_needs_three_parallel_thresholds():
    a=np.array([[1,0],[0,1],[1,0],[0,1]],bool)
    x=np.arange(4,dtype=float)[:,None]
    n,tests=min_bits(a,x,.2)
    assert n==3 and check_code(a,x,.2,tests)
    assert depth_two(x,.2,a) is not None


def test_singleton_failure_and_universal_action():
    y=np.array([[1.],[2.]])
    assert min_bits(np.array([[True],[False]]),y,.1)[0] is None
    assert min_bits(np.ones((2,1),bool),y,.1)[0]==0


def test_general_witness_formula_and_fixed_code_against_enumeration():
    rng=np.random.default_rng(192)
    for _ in range(120):
        cap=rng.integers(1,9,size=(5,3))
        y=rng.integers(0,9,size=(5,2)).astype(float)
        err=rng.choice([0,.5,1.,1.5])
        floor,_=analog(cap,y,err)
        assert floor==brute_analog(cap,y,err)
        allowed=cap>=5
        k,tests=min_bits(allowed,y,err)
        assert (k is None)==(floor<5)
        if k is not None:
            assert check_code(allowed,y,err,tests)
        opts=list(thresholds(y,err))
        for b in range(3):
            ok=any(check_code(allowed,y,err,t) for t in combinations(opts,b))
            if ok:
                assert k is not None and k<=b
            if k==b:
                assert ok
        assert (one_bit(cap,y,err)[0]>=5)==(k is not None and k<=1)


@pytest.mark.parametrize("r",POINTS)
def test_12kw_thermal_pattern_and_monotone_prefix(r):
    p=loads()
    v,i=flow(apply(p,12000),r)
    assert np.array_equal(safe(v,i),~np.eye(3,dtype=bool))
    cap=continuous(p,r)
    grid,reentry=discrete(p,r)
    np.testing.assert_array_equal(np.floor(cap/25)*25,grid)
    assert reentry==0
    v,i=flow(p,r)
    np.testing.assert_allclose(i[:,0],i[:,1]+i[:,2],atol=1e-8)
    np.testing.assert_allclose(v[:,1:]*i[:,1:].conj(),p,atol=1e-6)
    assert min_bits(cap>=12000,abs(v[:,1])/E,ERR)[0]==(None if r==.04 else 1)
    assert min_bits(cap>=12000,abs(v[:,0])/E,ERR)[0]==1


def test_reversed_voltage_rule_and_certified_roots():
    roots=certify()["brackets"]
    for target,br in zip((.004,0.,-.004),roots,strict=True):
        r=crossing(target)
        assert float(br["left"])<r<float(br["right"])
        assert abs(branch_gap(r)-target)<1.e-10
    assert gap(.005)>2*ERR and gap(.075)<-2*ERR


def test_nine_state_fork_separates_encoder_from_parallel_comparators():
    p=loads("independent")
    a=safe(*flow(apply(p,12000),.04))
    y=abs(flow(p,.04)[0])/E
    assert min_bits(a,y[:,1],ERR)[0] is None
    assert min_bits(a,y[:,0],ERR)[0]==3
    assert depth_two(y[:,0],ERR,a) is not None


def test_load_uncertainty_widens_the_unresolvable_interval():
    from evals.fork_information.perturb import bracket,separation
    left,right=bracket(0),bracket(1)
    assert left[1]<crossing(2*ERR)<crossing(-2*ERR)<right[0]
    assert [max(separation(r))>0 for r in POINTS]==[True,False,True]
