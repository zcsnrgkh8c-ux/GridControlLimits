"""Independent gradient, topology, packet and information isolation regressions."""
import numpy as np
import pytest

from evals.joint_sensing import network as n
from evals.joint_sensing.data import context
from evals.joint_sensing.grids import shapes, jobs, make_tree, specs
from evals.joint_sensing.evaluate import joint_policy,select
from evals.joint_sensing.holdout import exclusions
from evals.joint_sensing.train import cutoff


def test_topologies_are_disjoint_and_terminal():
    assert len(set(shapes().values()))==12
    assert len(set(jobs()))==192
    for i,name in enumerate(shapes()):
        edges,tips=make_tree(i)
        assert len(edges)==28+i
        text=specs(name)["master_dss_content"]
        assert text.count("New Line.")==len(edges)
        assert all(f"bus1=a{a} bus2=a{b} " in text for a,b in edges)
        assert not set(tips).intersection(a for a,b in edges)


@pytest.mark.parametrize("align",[0.,n.ALIGN])
def test_joint_gradient_matches_finite_differences(align):
    rng=np.random.default_rng(37)
    w=n.init(7,4)
    teacher={k:w[k].copy() for k in ("e","eb")}
    args=[rng.normal(size=(15,d)) for d in (7,4,4,4)]
    loss,grad,_=n.loss_grad(w,teacher,*args,align)
    assert np.isfinite(loss)
    for name,v in w.items():
        ix=np.unravel_index(np.argmax(abs(grad[name])),v.shape)
        base=v[ix]
        v[ix]=base+1e-5
        hi=n.loss_grad(w,teacher,*args,align)[0]
        v[ix]=base-1e-5
        lo=n.loss_grad(w,teacher,*args,align)[0]
        v[ix]=base
        assert (hi-lo)/2e-5==pytest.approx(grad[name][ix],abs=1e-7)


def test_teacher_is_detached_and_value_is_action_permutation_invariant():
    rng=np.random.default_rng(4)
    x,h,m,y=[rng.normal(size=(6,d)) for d in (7,4,4,4)]
    w=n.init(7,8)
    teacher={k:w[k].copy() for k in ("e","eb")}
    a,v,_=n.forward(w,x,h,m)
    ix=[1,2,0,4,5,3]
    perm,val,_=n.forward(w,x[ix],h[ix],m[ix])
    np.testing.assert_allclose(a[ix],perm)
    np.testing.assert_allclose(v,val)
    g=n.loss_grad(w,teacher,x,h,m,y,0.)[1]
    teacher["eb"]+=1
    h2=n.loss_grad(w,teacher,x,h,m,y,0.)[1]
    for k in g:
        np.testing.assert_array_equal(g[k],h2[k])
    assert not np.allclose(g["p"],n.loss_grad(w,teacher,x,h,m,y,n.ALIGN)[1]["p"])


def test_policy_without_truth_and_fixed_partition_control():
    g={"policies":[dict(start=0,stop=1,cells=[[0,1,2]],family="none",bit_cost=0),
                   dict(start=1,stop=3,cells=[[0],[1,2]],family="A0",bit_cost=1)]}
    d={"score_"+k:np.ones((3,60,3,4)) for k in ("direct","jepa","local","physics")}
    d["risk"]=np.zeros((3,60,3,6))
    for k in ("direct","jepa"):
        d["value_"+k]=np.full((3,60),5.)
        d["value_"+k][0]=-5.
    cuts={k:0 for k in ("local","physics","direct","jepa","risk_local")}
    out=select(g,d,cuts)
    assert out["jepa"][0]["family"]=="A0"
    assert out["jepa_fixed"][0]==out["risk_local"][0]
    assert joint_policy(g,dict(d,common=None,state=None),"jepa",0)[0]==out["jepa"][0]


def test_high_recall_threshold_respects_ties():
    meta=dict(groups=[dict(policies=[dict(cells=[[0,1,2]],start=0,stop=1)])])
    score=np.ones((1,60,3,4))
    score[0,0,:2,1]=0
    y=np.ones((1,60,3),bool)
    assert cutoff(meta,y,score)["cut"]==0
    score[0,0,1,1]=1
    assert cutoff(meta,y,score)["cut"]==1


def test_unknown_is_never_a_negative():
    b=dict(feeder="f",bus="x",scale=1,existing_kw=150,states={})
    for h in "ABC":
        b["states"][h]=dict(before=dict(grade="GREEN"),after={
            str(p):{a:dict(grade="GREEN") for a in "ABC"} for p in range(5,301,5)})
    b["states"]["A"]["after"]["10"]["B"]["grade"]="UNKNOWN"
    assert exclusions(b)["points"]==1
