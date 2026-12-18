"""Independent small-network, abstract decision and witness checks."""
from itertools import product
import numpy as np
import pytest
from evals.margin_information.feeders import Feeder,Circuit,E
from evals.robust_information.config import windows
from evals.robust_information.tube import Tube,floor_abs
from evals.robust_information.bounds import bounds,distance,commissioning
from evals.robust_information.projection import radial_radii,certified
from evals.robust_information.transfer import cross,fixed
from evals.robust_information.counterexample import point,H,L,power,current,EPS_A


def test_disjoint_windows():
    for name,n in [("Urban",24),("Rural",168)]:
        ranges=windows(name)
        assert sorted(i for a,b in ranges for i in range(a,b))==list(range(n))


def test_complementary_actions_meet_at_closed_endpoint():
    cap=np.array([[1.,4.],[4.,1.]])
    y=np.zeros((2,1,3))
    y[0,0,0]=2
    outer=distance(y,0*y,0,True)["all"]
    inner=distance(np.vstack((y,y)),np.zeros((4,1,3)),0,False)["all"]
    for eps,true in [(1.,3.),(.999,0.)]:
        res=bounds(cap,cap,cap,outer,inner,np.zeros_like(cap,bool),eps)
        assert res["loss_lo"]==res["loss_hi"]==true
    assert commissioning(y,cap,1.)==0


@pytest.mark.parametrize("seed",range(5))
def test_bounds_contain_exhaustive_adversarial_substates(seed):
    rng=np.random.default_rng(seed)
    for _ in range(25):
        y=rng.random((4,2,3))
        r=.1*rng.random(y.shape)
        extra=y[:,None]+r[:,None]*rng.uniform(-1,1,(4,4,2,3))
        obs=np.concatenate((y[:,None],extra),axis=1)
        c=rng.uniform(.1,20,(4,5,2))
        low=c.min(1)
        forced=c.max(1)<low.max(1).min()
        o=distance(y,r,0,True)["all"]
        two=np.vstack((y,extra[:,0]))
        i=distance(two,0*two,0,False)["all"]
        eps=.24
        b=bounds(low,c[:,0],c[:,1],o,i,forced,eps)
        costs=c.reshape(-1,2)
        obs=obs.reshape(-1,2,3)
        full=costs.max(1).min()
        info=full
        for left,right in product(range(len(costs)),repeat=2):
            if abs(obs[left]-obs[right]).max()<=2*eps:
                info=min(info,max(costs[left,0],costs[right,1]))
        assert b["full_lo"]<=full<=b["full_hi"]
        assert b["info_lo"]<=info<=b["info_hi"]
        assert b["loss_lo"]<=full-info+1.e-8 and full-info<=b["loss_hi"]+1.e-8


def test_interpolated_radial_bound_and_projection():
    s=np.array([[[0.,0.,0.],[650,450,260],[2100,4100,1210]]],complex)*(1+.14j)
    z=np.zeros((3,4),complex)
    z[1]=.023+.015j
    z[2]=.066+.031j
    z[2,3]*=1.3
    net=Feeder("toy",120.,["s","u","w"],[-1,0,1],z,s,1,np.ones(3,bool),0)
    f=Tube(Circuit(net))
    load=f.demand()
    d=.1*load
    p=f.point(load)
    r=radial_radii(f,p,d)
    last=f.injection(load,6,12000.)
    assert certified(f,p,last,d).all()
    assert (r>=0).all()
    hi=f.nominal_upper(load,6)
    bound=f.path(load,6,hi,abs(d))
    assert 12000<bound[0]<hi[0]
    for signs in product((-1,1),repeat=6):
        x=load.copy()
        x[:,3:]+=d[:,3:]*np.array(signs)
        assert (abs(abs(f.point(x).v)-abs(p.v))<=E*r.reshape(1,-1)+1.e-8).all()
        assert f.slack(f.injection(x,6,bound)).min()>0
    assert floor_abs(np.array([1+1j]),np.array([-1+1j]))[0]==pytest.approx(1.)


def test_frozen_rule_and_joint_window_conflicts():
    # Same reading, different viable phase. Both separate capacities equal 10.
    d=(np.array([[10.,1.]]),np.zeros((1,3)),np.ones((1,3)))
    t=(np.array([[1.,10.]]),np.zeros((1,3)),np.ones((1,3)))
    assert cross(d,t)==1 and cross(d,d)==cross(t,t)==10
    assert fixed(d,t,t)[2]=="fails"
    assert fixed(d,d,d)[2]=="safe"


def test_nonlinear_thermal_example():
    assert point(90.,.05)["eta"]>point(90.,0.)["eta"]
    assert point(91.8,.06)["eta"]==0
    for r in np.arange(0,71)/1000:
        a=point(91.8,r)
        assert current(a["heavy_W"])-current(a["light_W"])<=2*EPS_A+1.e-9
        assert H*(1-r)<=a["heavy_W"]<=H*(1+r)
        assert L*(1+r)==a["light_W"]
        assert a["full_W"]==pytest.approx(power(100.)-a["balanced_W"])
        assert current(a["heavy_W"]+a["info_W"])<=100+1.e-8
