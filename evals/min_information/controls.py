"""Exploratory controls added after checking the two fixed resistance points."""
import math,json
from .exact import E,X_R,OUT,EPS,voltage,states,analytic,critical
import numpy as np


def thermal(r,amps):
    v=math.sqrt(E*E-(X_R*r*amps)**2)-amps*r
    if v<.95*E:
        raise ValueError("Voltage constraint active")
    return v*amps


def controls():
    r=.01
    p=states("I")
    row=analytic("I",.05,EPS)
    target=row["one"]+11500
    critical_amp=target/float(voltage(r,target))
    y=voltage(r,p)/E
    w=(y.min(0)+y.max(0))/2
    err=w-y
    assert np.abs(err).max()<EPS
    # Common-mode bias drops out of the A-B comparison. Tie means C is heavy.
    for h,row_y in enumerate(y):
        a=0 if row_y[0]>=row_y[1] else 1
        assert a!=h
    result=dict(critical_current=critical_amp,identical_observation=w.tolist(),
                error_witness=err.tolist(),voltage_profiles=y.tolist(),
                ratings={str(i):thermal(.01,i)-11500 for i in (80,100,120)},
                common_bias_comparison_W=thermal(.01,80)-2300,
                aperture={g:float(np.ptp(voltage(.01,states(g)[:,0]))/(2*E)) for g in ("I","II")})
    (OUT/"controls.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    return result


if __name__=="__main__":
    print(controls())
