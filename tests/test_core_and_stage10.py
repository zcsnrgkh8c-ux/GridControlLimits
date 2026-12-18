from itertools import product
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
from gridlimits import Feeder, Circuit, Tube, E
from gridlimits.physics import carson,build
from gridlimits.ramp import ladder
from evals.safe_control.policy import decoder,frontier,words
from evals.fidelity.study import two_bus


def example():
    loads=np.array([[[0,0,0],[3000,1000,2000]]],complex)
    return Feeder("example",100,["0","1"],[-1,0],
         np.array([[0]*4,[.012+.01j]*4]),loads,3,np.array([False,True]),0,
         np.array([0.,.1]))


def test_carson_and_neutral():
    z=carson(.12,150)
    B=np.vstack([np.eye(3),-np.ones(3)])
    assert (z.imag>0).all()
    np.testing.assert_allclose(z,z.T)
    np.testing.assert_allclose(B.T@z@B,B.T@carson(.12,150,rho=150.)@B,atol=1e-12)
    assert np.all(np.linalg.eigvalsh(z.real)>0)
    with pytest.raises(ValueError):
        carson(.12,150,spacing=.001)


def test_old_return():
    n=example()
    np.testing.assert_allclose(Circuit(n).blocks[1],(.012+.01j)*(np.eye(3)+np.ones((3,3))))


def test_source_and_equilibrium():
    f=Tube(build(example(),"low"))
    assert abs(f.e[0])==pytest.approx(.98*E)
    pt=f.point(f.demand())
    currents=f.c.currents(pt.i)
    np.testing.assert_allclose(currents.sum(2),0,atol=1e-12)
    assert pt.residual.max()<1.e-6


def test_neutral_limit_and_precondition():
    f=Tube(build(example(),"rated"))
    f.c.limits[1,3]=.1
    pt=f.point(f.demand())
    assert f.enclose(pt,pt,abs(f.demand())*0)[1].all()
    pre,lev=ladder(f,f.demand(),1,1000)
    assert not pre.any() and not lev.any()


def test_ramp_bounds_and_monotonicity():
    f=Tube(build(example(),"rated"))
    s=f.demand()
    pre,cert=ladder(f,s,1,25000,rho=.01)
    _,exact=ladder(f,s,1,25000,strict=True)
    assert pre.all() and (cert<=exact).all()
    for a in range(2):
        for p in np.linspace(0,2500*cert[0,a],30):
            assert f.slack(f.injection(s,f.index(1,a),p)).min()>0


def test_no_spurious_bit_patterns():
    r=dict(base=[1],lo=.99,hi=1.01,levels=[5,9])
    assert words(r,"both")==[(1,1),(1,2)]
    assert words(dict(r,lo=.98,hi=.99),"both")==[(1,0),(1,1)]


def test_decoder_uses_common_safe_action():
    rows=[dict(base=[0],lo=.96,hi=.97,levels=[4,9]),
          dict(base=[0],lo=1.,hi=1.01,levels=[10,2])]
    assert decoder(rows,"update")[(0,0)]==(0,4)
    assert decoder(rows,"low")=={(0,0):(1,9),(0,1):(0,10)}
    assert decoder(rows,"curtail")[(0,0)]==(0,4)
    assert decoder(rows,"abstain")[(0,0)]==(0,0)


def test_frontier_exact():
    rng=np.random.default_rng(920)
    groups=[[dict(bits=c*(i+1),served_mW=int(rng.integers(100))) for c in (0,1,1,2)]
            for i in range(5)]
    all_pairs=[(sum(m["bits"] for m in ms),sum(m["served_mW"] for m in ms)) for ms in product(*groups)]
    observed={(b,y) for b,y,_ in frontier(groups)}
    assert observed=={(b,y) for b,y in all_pairs if not any(
        x<=b and z>=y and (x,z)!=(b,y) for x,z in all_pairs)}


def test_inversion_is_group_dependent():
    for g,want in (("I",False),("II",True)):
        low,high=[two_bus(g,r,"rated") for r in (.01,.05)]
        assert low["full_W"]>high["full_W"]
        assert bool(low["voltage_W"]<high["voltage_W"])==want


def test_dll_process_exits():
    p=subprocess.run([sys.executable,"-B","-c",
        "from gridlimits import run_dss,dss_worker;run_dss(lambda:dss_worker().DSS.NewContext())"],
        cwd=Path(__file__).resolve().parents[1],timeout=30)
    assert p.returncode==0
