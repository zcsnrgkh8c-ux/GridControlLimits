"""Regression cases from the first one-bit experiment, without accessing new labels."""
from copy import deepcopy

import numpy as np
import pytest

from evals.active_sensing.audit import replay_sensor
from evals.active_sensing.calibrate import group_weights,weighted_retain_cut
from evals.active_sensing.evaluate import fixed_policy,choose_learned,choose_risk,bootstrap_compare
from evals.active_sensing.freeze import check
from evals.active_sensing.grids import validate_shapes,make_tree,signature,jobs
from evals.active_sensing.packets import policies
from evals.active_sensing.risk import logistic,sigmoid


def test_realization_recovered_per_phase():
    before=[dict(p=0,q=0,head_v=1,vabc=row) for row in
            [(1.00381818,1.01180948,1.00800638),(1.00737982,1.00387855,1.01237504),
             (1.01174559,1.00743667,1.00445344)]]
    choices=[]
    for p in policies(before):
        mse=[sum(len(c)*np.var([before[i]["vabc"][s] for i in c]) for c in p.cells)
             for s in range(3)]
        choices.append(dict(p.json(),mse=mse))
    group={"policies":choices}
    b=fixed_policy(group,1)
    a=next(p for p in choices if p["cells"]==b["cells"])
    assert a["sensor"]==0 and b["sensor"]==1
    assert b["cut"]==pytest.approx(1.009623075)
    replay_sensor(before,b)
    with pytest.raises(ValueError):
        replay_sensor(before,dict(b,cut=a["cut"]))


def test_calibration_ties_and_hidden_state_mass():
    valid=np.ones((3,1,1),bool)
    meta={"groups":[{"policies":[dict(start=0,stop=2,cells=[[0],[1,2]])]},
                    {"policies":[dict(start=2,stop=3,cells=[[0,1,2]])]}]}
    np.testing.assert_allclose(group_weights(meta,valid).ravel(),[1/3,2/3,1])
    w=np.ones(20)
    assert weighted_retain_cut(w,w>0,w)==1
    assert weighted_retain_cut([0,0]+[1]*18,w>0,w)==0
    assert weighted_retain_cut([0]+[1]*19,w>0,w)==1


@pytest.mark.parametrize("field",["best_fixed_sensor","topologies","seeds","conditions","hashes"])
def test_derived_fields_sealed(field):
    expected=dict(best_fixed_sensor=1,topologies={"a":[]},seeds=[7],conditions=[1],hashes={"a":"x"})
    changed=deepcopy(expected)
    changed[field]=0
    with pytest.raises(RuntimeError):
        check(changed,expected)


def test_prediction_only_and_two_distinct_risks():
    group=dict(policies=[dict(start=i,stop=i+1,bit_cost=1,family=str(i),cells=[[0,1,2]])
                         for i in range(2)])
    d=dict(score_local=np.ones((2,60,3,4)),risk=np.zeros((2,60,3,6)))
    assert choose_learned(group,d,"local",0)[0]["family"]=="0"
    for channel in (4,5):
        d["risk"].fill(0)
        d["risk"][0,0,0,channel]=.5
        assert choose_risk(group,d,"local",0)[0]["family"]=="1"
        fake=dict(d,common=None,state=None)
        assert choose_risk(group,fake,"local",0)[0]["family"]=="1"
    with pytest.raises(ValueError):
        bootstrap_compare([{"key":"a"}],[{"key":"b"}])


def test_new_topologies_and_logit():
    assert len(set(jobs()))==192
    assert not set(validate_shapes().values()) & {signature(make_tree(i,True)[0]) for i in range(12)}
    x=np.stack((np.ones(30),np.linspace(-1,1,30)),axis=1)
    prob=sigmoid(x@logistic(x,x[:,1]>0,np.ones(len(x))))
    assert prob[0]<.5<prob[-1]
