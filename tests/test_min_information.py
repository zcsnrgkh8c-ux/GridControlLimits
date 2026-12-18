"""Regression checks on exact guarantee, endpoint handling and AC residuals."""
import numpy as np
import pytest
from evals.min_information.exact import *
from evals.min_information.validate import classify,solve,capacity


@pytest.mark.parametrize("group,bits",[("I",1),("II",2)])
def test_minimum_message_code_and_voltage_cap(group,bits):
    cap=ceiling(.05)-states(group)
    assert codebook_size(cap>=12000)==(2 if bits==1 else 3)
    assert codebook_size(cap>20000) is None
    x=analytic(group,.05,EPS)
    assert x["ideal_bits"]==bits
    assert x["one"]==(x["full"] if bits==1 else x["none"])


def test_pairwise_intersections_do_not_certify_action():
    t=(ceiling(.05)-states("I"))>=12000
    assert all((x&y).any() for x,y in combinations(t,2))
    assert not t.all(0).any()


def test_voltage_vector_ambiguous_at_contact():
    y=np.array([[.75,1,1],[1,.75,1],[1,1,.75]])
    tests=[(0,.875),(1,.875),(2,.875)]
    assert any(len(s)==3 for _,s in messages(y,.125,tests))
    assert all(len(s)==1 for _,s in messages(y,.124,tests))


@pytest.mark.parametrize("group",["I","II"])
def test_critical_resistance_and_ac(group):
    t=critical(group,EPS)
    assert analytic(group,t-1e-7,EPS)["min_voltage_bits"]=="impossible"
    assert analytic(group,t+1e-7,EPS)["min_voltage_bits"]!="impossible"
    for r in (.005,.01,.05,.13):
        p=states(group)
        v,i=solve(r,p,0,1.)
        np.testing.assert_allclose(abs(v),voltage(r,p),rtol=1.e-10)
        np.testing.assert_allclose(v*i.conj(),p,atol=1.e-6)
        assert classify(v,i).all()
        assert voltage(r,ceiling(r))==pytest.approx(ceiling(r)/I)


def test_coupled_numerical_counterexample():
    a,b=[capacity("I",r,"combined") for r in (.01,.05)]
    assert a["full"]>b["full"] and a["one"]<b["one"]
    assert a["common_observation"] and a["two"]==a["none"]
