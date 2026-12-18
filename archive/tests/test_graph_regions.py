"""Structural, numerical and physical checks for the offline graph experiment."""
from __future__ import annotations

import numpy as np
import pytest

from evals.constraint_regions import network as base
from evals.constraint_regions.dataset import geometry
from evals.graph_regions.features import messages
from evals.graph_regions.grids import DESIGN, make_tree, specs, validate_shapes, jobs
from evals.graph_regions.network import (
    MODES,initialize,forward,loss_grad,physical_score,
)
from evals.graph_regions.physics import ROT,unbalance,approx,read_grid,ev
from evals.graph_regions.evaluate import leak_counts,meets
from voltpilot.engine import _run_on_dss_thread, _get_dss_on_worker, OpenDSSEngine
from voltpilot.standards import load_standard_profile


def test_structural_split_not_a_bus_rename():
    shapes=validate_shapes()
    assert len(shapes)==len(set(shapes.values()))==12
    assert not set(shapes.values()).intersection(geometry().values())
    assert len(set(jobs()))==192
    for j,name in enumerate(DESIGN):
        edges,ends=make_tree(j)
        assert len(set(ends))==4
        assert all(a<b for a,b in edges)
        assert all(x not in [u for u,v in edges] for x in ends)
        assert specs(name)["master_dss_content"].count("New Line.edge")==len(edges)


def test_adjacency_two_hops_and_invariance_to_index_order():
    a=np.array([[0,1,0],[.5,0,.5],[0,1,0]])
    x=np.array([[[[0.],[2.],[8.]]]])
    centers=np.array([[[0,2]]])
    actual=messages(x,a,centers)
    np.testing.assert_array_equal(actual[0,0,0,:,0],[0,2,4])
    perm=np.array([1,2,0])
    renamed=messages(x[:,:,perm],a[perm][:,perm],np.argsort(perm)[centers])
    np.testing.assert_array_equal(actual,renamed)


def samples():
    rng=np.random.default_rng(93)
    return (rng.normal(size=(18,4)),rng.normal(size=(18,31)),rng.normal(size=(18,4)),
            rng.normal(size=(18,5,3,15)))


@pytest.mark.parametrize("mode",MODES)
def test_graph_backprop(mode):
    rng=np.random.default_rng(23)
    w,_=initialize(31,7)
    args=(initialize(31,31)[0],*samples(),rng.normal(size=(18,4)),mode)
    _,g,_=loss_grad(w,*args)
    assert np.linalg.norm(g["g"])>1e-6
    for k,v in list(w.items()):
        d=rng.normal(size=v.shape)
        w[k]=v+1e-6*d
        up=loss_grad(w,*args)[0]
        w[k]=v-1e-6*d
        down=loss_grad(w,*args)[0]
        w[k]=v
        assert (up-down)/2e-6==pytest.approx(float((g[k]*d).sum()),abs=2e-6)


def test_neighbors_and_teacher_affect_only_corresponding_models():
    w,_=initialize(31,7)
    a=initialize(31,31)[0]
    b=initialize(31,79)[0]
    h,x,lin,graph=samples()
    alt=graph.copy()
    alt[:,:,1:,:]*=-3
    for mode in MODES:
        u=forward(w,h,x,lin,graph,mode)[0]
        v=forward(w,h,x,lin,alt,mode)[0]
        assert np.allclose(u,v)==mode.startswith("local")
        first=loss_grad(w,a,h,x,lin,graph,h,mode)[0]
        second=loss_grad(w,b,h,x,lin,graph,h,mode)[0]
        assert (first!=second)==mode.endswith("_jepa")


def test_same_sampling_and_physics_skip():
    w,rng=initialize(31,7)
    other=np.random.default_rng(7)
    base.initialize(31,other)
    np.testing.assert_array_equal(rng.integers(100, size=50),other.integers(100,size=50))
    w["d"].fill(0)
    result=forward(w,*samples(),"graph")[0]
    np.testing.assert_allclose(result,physical_score(samples()[2]))


def test_negative_sequence_and_common_rotation():
    pos=np.array([1,ROT**2,ROT])
    neg=np.conj(pos)
    assert unbalance(pos)==pytest.approx(0.,abs=1e-10)
    assert unbalance(pos+.043*neg)==pytest.approx(4.3)
    assert unbalance(1j*(pos+.043*neg))==pytest.approx(4.3)


def test_line_and_unbalance_in_actual_power_flow():
    def run():
        eng=OpenDSSEngine()
        std=load_standard_profile("cn_dlt2041_2025")
        snap=eng.run_power_flow("cn_10kv_demo",std,.6,[ev("b6",.6,150,"B")],save_snapshot=False)
        g=read_grid(_get_dss_on_worker().DSS.ActiveCircuit,"b6")
        initial,actions=approx(g,std,(0,100))
        assert g["current_error"]<1e-3 and g["residual"]<1e-4
        np.testing.assert_allclose(actions[0],np.broadcast_to(initial,actions[0].shape))
        assert np.linalg.norm(actions[1,0]-actions[1,1])>.01
        m=initial.min(axis=0)
        assert std.thermal_red_pct-30*m[2]==pytest.approx(snap.metrics.max_line_loading_pct,abs=.0051)
        assert std.unbalance_short_max_pct-2*m[3]==pytest.approx(snap.metrics.max_unbalance_pct,abs=.00051)
    _run_on_dss_thread(run)


def test_thermal_and_imbalance_may_overlap():
    valid=np.array([[1,1,0,1],[1,1,0,0],[0,1,1,0]],dtype=bool)
    decision=np.array([1,0,1],dtype=bool)
    rates=leak_counts(valid,decision)
    assert rates["line_thermal"]["n"]==rates["unbalance"]["n"]==2
    assert rates["line_thermal"]["exclusive_pct"]==100
    assert rates["unbalance"]["exclusive_pct"] is None
    base_case=dict(primary=dict(error=10,wrong_share=6),constraint_leaks={
        "line_thermal":dict(admitted=2),"unbalance":dict(admitted=0)})
    current=dict(primary=dict(error=8,wrong_share=5,miss=4),constraint_leaks={
        "line_thermal":dict(violations=5,admitted=0),"unbalance":dict(violations=5,admitted=1)})
    assert not meets(current,base_case)


def test_unverified_fresh_groups_are_excluded_without_relabeling():
    from evals.graph_regions.validation import unverified_actions,verified_fresh
    block={"states":{"A":{"after":{"5":{
        "A":{"grade":"RED"},"B":{"grade":"UNKNOWN"},"C":{"grade":"YELLOW"}}}}}}
    assert unverified_actions(block)==1
    panels,linear,graph,excluded=verified_fresh()
    incomplete=[x for x in excluded if "unverified" in x]
    assert len(panels)==147 and len(incomplete)==13
    assert sum(x["unverified"] for x in incomplete)==369
    assert linear.shape==(317,60,3,4) and graph.shape[:4]==(317,60,3,5)
    assert linear.size//4==57060
    assert all(np.isfinite(p.future).all() for p in panels)
