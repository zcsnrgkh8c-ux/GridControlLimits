"""Cross-check placement with raw common-observation tests independent of set cover."""
from itertools import combinations, product
import numpy as np
import pytest
from evals.radial_information.network import CASES, ERR, Tree, Feeder, paths, demand
from evals.radial_information.scale import extended, rule
from evals.radial_information.sensors import cover, decode, design
from evals.radial_information.study import example, fork_regression, scan


def test_non_topological_order_and_cycle():
    f=Feeder(Tree("x",(-1,0,3,1,1),(1,2,3,4,5)))
    assert np.isclose(f.z[6,12],.003*(1+.4j))
    assert np.isclose(f.z[6,9],.007*(1+.4j))
    with pytest.raises(ValueError):
        paths((-1,2,1))
    with pytest.raises(ValueError):
        paths((-1,3,0))


def test_closed_contact_three_way_and_repeated_thresholds():
    y=np.zeros((3,3))
    y[:,0]=[0,1,2]
    # Pairwise common actions exist. No common action across all three.
    good=~np.eye(3,dtype=bool)
    assert design(y,y*0,good,1)["status"]=="indistinguishable"
    assert design(y,y*0,good,.99)["status"]=="ok"
    # Same scalar sampled once. Three distinct actions need two cuts.
    rec=design(y,y*0,~good,.25)
    assert len(rec["tests"])==2 and len(rec["channels"])==1
    assert len(decode(y,y*0,.25,~good,rec["tests"]))==3
    with pytest.raises(ValueError):
        design(y,y*0,good,np.nan)
    assert design(y,y*0,good|[True,False,False],10)["sites"]==[]
    assert design(y,y*0,good&False,0)["status"]=="no_action"


def test_set_cover_against_brute_force():
    rng=np.random.default_rng(223)
    for _ in range(100):
        masks=rng.integers(0,64,size=8).tolist()
        index,_=cover(masks,6)
        optimum=next((k for k in range(1,9) if any(
            np.bitwise_or.reduce(c)==63 for c in combinations(masks,k))),None)
        assert (None if index is None else len(index))==optimum


@pytest.mark.parametrize("tree",CASES,ids=lambda t:t.name)
def test_all_modes_and_channel_lower_bound(tree):
    r=example(tree)  # Includes 511 mode groups x 512 placements, center and enclosure
    m=Feeder(tree).model()
    assert r["0.25"]["center"]==r["0.25"]["outer"]=="universal"
    assert r["19"]["center"]=="no_action"
    assert r["current_1A"]["intervals"]["tests"]==[2,2]
    n=r["intervals"]["channels"][0]
    if n is None:
        assert "compact" in tree.name and r["center"]["status"]=="indistinguishable"
        return
    assert n in (2,4) and r["intervals"]["tests"]==[n,n]
    assert r["4"]["intervals"]["tests"]==[1,1]
    # Check every (n-1)-channel selection. Pair conflicts alone suffice here
    # if no selection can separate them. Include triples to avoid assuming it.
    y=m["center"]
    bad=[list(g) for size in (2,3) for g in combinations(range(9),size)
         if not m["actual"][list(g)].all(0).any()]
    split=np.array([np.ptp(y[g],axis=0)>2*ERR for g in bad])
    smaller=np.array(list(combinations(range(27),n-1)))
    assert not split[:,smaller].any(2).all(0).any()
    # Directly enumerate possible reports at both ends of each chosen interval.
    tests=r["outer"]["on_sites"]
    assert len(set(j for j,_ in tests))==len(tests)==n
    for h in range(9):
        for signs in product((-1,1),repeat=n):
            bits="".join(str(int(y[h,j]+sign*(m["radius"][h,j]+ERR)>=cut))
                         for sign,(j,cut) in zip(signs,tests,strict=True))
            actions=r["outer"]["selected_decoder"][bits]["actions"]
            assert actions and m["guaranteed"][h,actions].all()


def test_old_fork_and_critical_neighbours():
    assert [r["tests"][1] for r in fork_regression()]==[1,None,1]
    assert scan(13.29)["min_sites"]==2 and scan(13.31)["min_sites"]==1
    assert scan(12.5)["linear_sites"]==1 and scan(12.5)["min_sites"]==2


@pytest.mark.parametrize("n",[33,65,129])
def test_scale(n):
    for name,expected in (("split",2),("spine",1),("short",None)):
        t=extended(n,name)
        result=rule(t)
        assert result["intervals"]["sites"]==[expected,expected]
        assert result["collapse"]==(expected is None)


def test_enclosure_with_complex_loads_and_failed_certificate():
    rng=np.random.default_rng(4)
    f=Feeder(CASES[11])
    s,d=demand()
    s=s*(1+.18j)
    v,i,dv,di,_=f.enclose(s,d)
    for _ in range(20):
        delta=d*rng.random(s.shape)*np.exp(2j*np.pi*rng.random(s.shape))
        w,j,_=f.solve(s+delta)
        assert (abs(w-v)<=dv).all() and (abs(j-i)<=di).all()
    with pytest.raises(ValueError,match="contraction"):
        f.enclose(s,d+500000)
