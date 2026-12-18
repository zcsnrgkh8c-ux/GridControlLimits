"""Temporal censoring, physical tubes, exact pair collisions, and prefix causality."""
from itertools import product
import numpy as np
import pytest

from evals.margin_information.feeders import Feeder
from evals.validity_information.config import decide,threshold,model,split
from evals.validity_information.envelope import Family,varied,chord
from evals.validity_information.lifetime import classify,events,repair
from evals.validity_information.replay import Alarm,tally,NAMES
from evals.validity_information.tighten import directional


def toy():
    z=np.zeros((4,4),complex)
    z[1:]=np.array([.04,.01,.028])[:,None]*(1+.4j)
    z[1:,3]*=1.6
    s=np.array([[[0.,0.,0.],[400,200,120],[1200,3700,210],[600,300,150]]],complex)*(1+.15j)
    s=np.vstack([s,s*1.2])
    return Feeder("toy",100.,["0","1","2","3"],[-1,0,1,1],z,s,3,np.ones(4,bool),0)


def test_time_partition():
    for label,h in [("Rural_T",168),("Urban_T",24)]:
        n,windows=split(label)
        assert [j for a,b in windows for j in range(a,b)]==list(range(n,h))


@pytest.mark.parametrize("power",[6500.,16000.,24000.])
def test_continuous_drift_chord(power):
    net=toy()
    p=dict(node=2,power=power)
    f=Family(net,p,slice(None))
    first=f.radii(.01,0.)
    last=f.radii(.05,.04)
    rng=np.random.default_rng(1201)
    for u in [0.,.25,.75,1.]:
        rho=.01+.04*u
        k=.04*u
        y,r,ok=f.evaluate(chord(first,last,u),0.)
        fam=Family(varied(net,k/2),p,slice(None))
        v,d,safe=directional(fam,rho,k,0.)
        for _ in range(6):
            c=model(varied(net,rng.uniform(0,k,net.z.shape)))
            base=net.powers*(1+rng.uniform(-rho,rho,net.powers.shape))
            obs,_=c.solve(base)
            assert (abs(obs-y)<=r+1.e-9).all()
            assert (abs(obs-v)<=d+1.e-9).all()
            for a,t in product((0,1),(.25,.85,1.)):
                z=base.copy()
                z[:,p["node"],a]+=power*t
                success=c.reserve(z).min(1)>0
                assert (success|~(ok[:,a]|safe[:,a])).all()


def test_first_closed_collision_and_relocation():
    # Opposite actions. Original meter becomes ambiguous exactly on timestamp 3.
    y=np.zeros((3,2,3))
    y[1,0]=10
    y[2,0]=2
    y[2,1]=10
    err=np.ones_like(y)
    bad=np.array([[False,True],[False,False],[True,False]])
    p=dict(site=0,triggers=[],default=0)
    for inner in [False,True]:
        assert events(y,err,bad,p,np.arange(1,4),4,inner).tolist()==[3,3,4]
    assert repair(y,err,~bad,p)==[0,1]
    assert repair(y,err,~bad,{"site":1})==[1]
    assert classify([3,3,4],[3,3,4],[0,1],3)=="add"
    assert classify([1,4,4],[2,4,4],[0],3)=="update"
    assert classify([1,1,1],[4,4,4],None,3)=="unresolved"


def test_frozen_closed_trigger():
    p=dict(default=1,triggers=[[1.,1.,1.,.25,.25,.25]])
    assert decide([1.,1.25,1.],p)==0
    assert decide([1.,1.251,1.],p)==1


def test_earliest_event_is_censored_and_future_is_hidden():
    x=np.array([[1.,.99,.98],[.97,1.,1.01],[1.01,1.,1.]])
    p=dict(ref=x.tolist(),thresholds=threshold(x))
    def stream(y):
        m=Alarm(p)
        return [m.observe(t) for t in y]
    y=x.copy()
    y[2]+=30
    assert stream(x)[:2]==stream(y)[:2]
    with pytest.raises(ValueError):
        Alarm(p).observe(x)
    def rec(event,flags):
        return dict(event=event,n=6,alerts=[flags]*len(NAMES))
    early=rec(1,[1]*6)
    first=rec(4,[0,1,0,1,1,1])
    clean=rec(None,[0,0,0,0,1,1])
    v=tally([early,first,clean],"deviation",2)
    assert (v["eligible"],v["cold"],v["hit"],v["lead"])==(1,1,1,2)
    assert v["tp"]==1 and v["fp"]==0 and v["neg"]==5 and v["clean_alarm"]==0
    assert v["random_expected"]==pytest.approx(2/3)
    assert tally([first],"deviation",1)["hit"]==0
