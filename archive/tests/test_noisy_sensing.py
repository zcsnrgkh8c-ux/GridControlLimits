"""Analytic observation channel, support-aware labels and physical veto checks."""
import numpy as np
import pytest
from evals.noisy_sensing.channel import channel,protected_group,gap
from evals.noisy_sensing.grids import jobs,shapes,DESIGN,specs
from evals.noisy_sensing.evaluate import record
from evals.noisy_sensing.policy import GUARD,correct,select
from evals.active_sensing.packets import policies


def fixture():
    before=[dict(p=100,q=0,head_v=1,vabc=row) for row in
            [(0.999,1.01,1.),(1.001,.99,1.),(1.002,.99,1.)]]
    group=dict(key=["example","a8",.5,100],policies=[])
    offset=0
    for p in policies(before):
        group["policies"].append(dict(p.json(),start=offset,stop=offset+len(p.cells)))
        offset+=len(p.cells)
    return before,group


def test_topologies_disjoint_and_high_sources():
    assert len(shapes())==16 and len(set(jobs()))==256
    assert sum(k.startswith("noise_high_") for k in DESIGN)==4
    for name in DESIGN:
        assert len(specs(name)["recommended_der_buses"])==4


def test_integrated_bit_flips_and_maximum_distance():
    before,g=fixture()
    p=g["policies"][1]
    assert p["sensor"]==0
    np.testing.assert_allclose(channel(before,p,.002),[[.75,.25],[.25,.75],[0,1]],atol=1e-12)
    stable=protected_group(g,before,.002)["policies"][1]
    assert stable["sensor"]==1 and gap(before,stable)==pytest.approx(.01)
    np.testing.assert_array_equal(channel(before,stable,.005),channel(before,p,0))
    assert len(protected_group(g,before,.02)["policies"])==1
    with pytest.raises(ValueError):
        channel(before,p,-.01)


def test_head_bins_cannot_mix_even_under_large_noise():
    before,_=fixture()
    before[2]["p"]=200
    p=policies(before)[1].json()
    law=channel(before,p,.2)
    assert law[2,-1]==1 and p["bits"][2]==0
    np.testing.assert_array_equal(law[:2,-1],0)


def test_decoded_support_is_not_the_nominal_answer():
    before,g=fixture()
    p=g["policies"][1]
    actual=np.ones((3,60,3,4),bool)
    actual[1,0,:,1]=False
    d=dict(pred=np.ones((2,60,3),bool),scores=np.ones((2,60,3)))
    result=record(g,p,d,before,actual,.002)
    assert result["fp"]==pytest.approx(9)
    assert result["individual_fp"]==pytest.approx(3)
    assert result["served_kw"]==0
    assert result["leaks"][1]==pytest.approx(3)


def test_unstable_response_never_rescues_and_guard_is_signed():
    shape=(1,60,3,4)
    group=dict(policies=[dict(cells=[[0,1,2]])])
    direct=np.zeros(shape)
    r=np.ones((1,3,60,3,4))
    change=np.zeros((1,3,60,3))
    r[:,:,2,0]=GUARD/2
    change[:,:,1]=.003
    upper,band,pq=correct(dict(groups=[group]),direct,r,change,.175)
    assert upper[0,0,0,1]>.175 and upper[0,0,0,0]==0
    assert (band[0,0]>.175).all()
    assert (band[0,1]==0).all()
    assert (band[0,2,0]<.175).all()
    assert (pq[0,2,0]<0).all()


def test_actions_are_invariant_to_absent_or_swapped_labels():
    before,g=fixture()
    n=g["policies"][-1]["stop"]
    inputs={}
    for mode in ["direct","jepa","upper","boundary","pq_only"]:
        inputs["score_"+mode]=np.ones((n,60,3,4))
        inputs["value_"+mode]=np.ones((n,60))
    a=select(g,before,inputs,.002)
    b=select(g,before,dict(inputs,common=None,state="invalid"),.002)
    for mode in a:
        assert a[mode][0]==b[mode][0]
        np.testing.assert_array_equal(a[mode][1]["pred"],b[mode][1]["pred"])
