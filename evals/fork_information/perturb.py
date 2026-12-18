"""Exploratory continuous perturbations of the three nominal rotations."""
from itertools import product
from fractions import Fraction as Q
import json
import numpy as np
from .network import E,ERR,POINTS,OUT,loads,flow,apply,safe
from .extension import scalar
from .rational import voltage_enclosure


def separation(r,delta=200):
    # For each type, lowest voltage occurs when both demands are largest.
    lowH=scalar(11500+delta,2300+delta,r)
    highH=scalar(11500-delta,2300-delta,r)
    lowL=scalar(2300+delta,25300+delta,r)
    highL=scalar(2300-delta,25300-delta,r)
    return (lowH-highL)/E-2*ERR,(lowL-highH)/E-2*ERR


def bracket(side):
    lo,hi=.005,.075
    for _ in range(42):
        mid=(lo+hi)/2
        if (separation(mid)[side]>0)==(side==0):
            lo=mid
        else:
            hi=mid
    z=int(lo*10**7)
    signs=[]
    for v in [z,z+1]:
        r=Q(v,10**7)
        if side==0:
            x,y=voltage_enclosure(r,11700,2500),voltage_enclosure(r,2100,25100)
        else:
            x,y=voltage_enclosure(r,2500,25500),voltage_enclosure(r,11300,2100)
        signs.append((x[0]-y[1]-Q(23,25),x[1]-y[0]-Q(23,25)))
    assert (signs[0][0]>0>signs[1][1] if side==0 else signs[0][1]<0<signs[1][0])
    return [z/1e7,(z+1)/1e7]


def main():
    p=loads()[:,None]+np.array(list(product([-200,200],repeat=6))).reshape(1,-1,2,3)
    flat=p.reshape(-1,2,3)
    allowed=np.repeat(~np.eye(3,dtype=bool),64,axis=0)
    results=[]
    for r in POINTS:
        v,_=flow(flat,r)
        passed=safe(*flow(apply(flat,12000.),r))
        np.testing.assert_array_equal(passed,allowed)
        for j,name in enumerate(["F","L","N"]):
            volts=abs(v[:,j,0])/E
            light=volts[64:]
            heavy=volts[:64]
            d=max(heavy.min()-light.max(),light.min()-heavy.max())-2*ERR
            if j==1:
                np.testing.assert_allclose(d,max(separation(r)),atol=1e-10)
            results.append(dict(bus=name,r=r,robust_slack=float(d),guaranteed=bool(d>0)))
    out=dict(delta_W=200,positions=3,vertex_actions=len(flat)*3*3,
             critical_brackets=[bracket(0),bracket(1)],observations=results)
    (OUT/"box.json").write_text(json.dumps(out,indent=2,allow_nan=False))
    print(out)


if __name__=="__main__":
    main()
