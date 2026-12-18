"""Rational enclosures for critical points. No dependence on the phasor solver."""
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
import json

OUT=Path(__file__).resolve().parents[2]/"outputs"/"information-20261217-fork"
B=Q(29,25)
S=Q(1,40)
N=Q(9,500)
R=Q(3,40)
SCALE=10**19
BRACKETS=(("0.0157774","0.0157775",Q(23,25)),
          ("0.0381349","0.0381350",Q(0)),
          ("0.0601979","0.0601980",-Q(23,25)))


def root_interval(a):
    if a<0:
        raise ValueError("No real solution")
    i=isqrt(a.numerator*SCALE**2//a.denominator)
    return Q(i,SCALE),Q(i+1,SCALE)


def bounds():
    # w = squared voltage at F, T = total branch active losses.
    w=50600
    # Include the later +/-200 W study as well as the nominal rotations.
    for p,r,imax2 in ((18400,R,7200),(25500,N,14000),(2500,R,134)):
        v2=w-2*r*p-B*r*r*imax2
        assert v2>Q(437,2)**2 and p*p<imax2*v2 and v2-B*r*r*imax2>47000
    t=7200*R+14000*N
    p=43900
    u=(p+t)**2+(B-1)*t*t
    assert u<w*210**2
    assert w+2*S*(p+B*t)+B*S*S*u/w < 230**2
    dt=2*S*B+2*B*S*S*(p+B*t)/w
    dw=1-B*S*S*u/w**2-dt*t/47000
    assert dt<Q(6,100) and dw>Q(998,1000)
    lr=(2*2500*134+2*B*R*134**2)/47000
    wp=dt*(134+R*lr)/dw
    lp=lr+134*wp/47000
    assert wp<9 and lp<16
    assert wp+5000+2*B*R*134+B*R**2*lp < 5040
    assert Q(5040,437)<Q(22600,460)
    # Difference between squared fork voltages, even with maximal losses on H.
    assert 2*S*(13000-B*t)-B*S*S*u/w > Q(92,100)*460
    return dict(max_T=float(t),min_total_derivative=float(dw),max_F_T=float(dt),
                max_light_w_derivative=float(wp),max_light_current2_derivative=float(lp))


def ell(p,t,w):
    a=w-2*t*p
    lo,hi=root_interval(a*a-4*B*t*t*p*p)
    return 2*p*p/(a+hi),2*p*p/(a+lo)


def voltage_enclosure(r,p,q):
    lo,hi=Q(50600),Q(52900)
    for _ in range(46):
        w=(lo+hi)/2
        a=ell(p,r,w)
        b=ell(q,N,w)
        def residual(t):
            return w+2*S*(p+q+B*t)+B*S*S*((p+q+t)**2+(B-1)*t*t)/w-52900
        if residual(r*a[1]+N*b[1])<0:
            lo=w
        elif residual(r*a[0]+N*b[0])>0:
            hi=w
        else:
            break
    vmin=lo-2*r*p-B*r*r*ell(p,r,lo)[1]
    vmax=hi-2*r*p-B*r*r*ell(p,r,hi)[0]
    return root_interval(vmin)[0],root_interval(vmax)[1]


def certify():
    proof=dict(bounds=bounds(),brackets=[])
    for left,right,t in BRACKETS:
        signs=[]
        for s in (left,right):
            h=voltage_enclosure(Q(s),11500,2300)
            light=voltage_enclosure(Q(s),2300,25300)
            signs.append([h[0]-light[1]-t,h[1]-light[0]-t])
        if not signs[0][0]>0>signs[1][1]:
            raise ArithmeticError("Uncertified bracket")
        proof["brackets"].append(dict(left=left,right=right,threshold_volts=str(t),
            residual_intervals_volts=[[str(x) for x in row] for row in signs]))
    return proof


if __name__=="__main__":
    proof=certify()
    (OUT/"rational.json").write_text(json.dumps(proof,indent=2))
    print(proof["bounds"],len(proof["brackets"]))
