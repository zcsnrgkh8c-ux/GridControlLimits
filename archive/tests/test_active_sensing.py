import numpy as np

from evals.constraint_regions import dataset as old
from evals.phase_jepa.data import ACCEPT,PHASES,Panel,cells_for,inputs,key
from evals.active_sensing.evaluate import continuous
from evals.active_sensing.grids import validate_shapes
from evals.active_sensing.models import MODELS,score
from evals.active_sensing.packets import (build_inputs,labels_for,make_panel,policies,
                                          mse_choice,validate_cells)


def eligible_cal():
    for block in old.raw("cal"):
        before=[block["states"][s]["before"] for s in PHASES]
        if all(o["grade"] in ACCEPT for o in before):
            return block
    raise AssertionError("No eligible calibration block")


def test_active_topologies_and_policy_partitions():
    assert len(validate_shapes())==12
    before=[eligible_cal()["states"][s]["before"] for s in PHASES]
    candidates=policies(before)
    assert candidates[0].family=="none" and len(candidates)>=2
    for p in candidates:
        validate_cells(p.cells)
        assert p.bit_cost<=1 and set(p.bits)<={0,1}
    assert mse_choice(candidates,before,0).cells==cells_for(before)


def test_external_cells_reproduce_frozen_input_packet():
    block=eligible_cal()
    before=[block["states"][s]["before"] for s in PHASES]
    expected=inputs(key(block),before,block["profile"])
    actual=build_inputs(key(block),before,block["profile"],expected.cells)
    for name in ("x","current","voltage","ridge"):
        np.testing.assert_allclose(getattr(actual,name),getattr(expected,name),rtol=0,atol=0)
    assert actual.cells==expected.cells


def test_labels_and_scores_are_separated():
    block=eligible_cal()
    before=[block["states"][s]["before"] for s in PHASES]
    policy=mse_choice(policies(before),before,0)
    panel,linear,graph,state_future=make_panel("cal",block,policy)
    future,again=labels_for(block,policy.cells)
    np.testing.assert_allclose(panel.future,future,rtol=0,atol=0)
    np.testing.assert_allclose(state_future,again,rtol=0,atol=0)
    for model in MODELS:
        first=score(model,panel,linear,graph)
        shaded=Panel(panel.inp,np.zeros_like(panel.future),np.zeros_like(panel.allowed))
        second=score(model,shaded,linear,graph)
        np.testing.assert_array_equal(first,second)


def test_continuous_capacity_rejects_reentry():
    assert continuous([False,True,True])==0
    assert continuous([True,False,True])==5
    assert continuous([True]*60)==300


def test_invalid_cells_fail_closed():
    for bad in ((),((0,1),),((0,1),(1,2)),((2,0,1),)):
        try:
            validate_cells(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
