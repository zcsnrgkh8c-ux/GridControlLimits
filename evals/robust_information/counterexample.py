"""Exact single-branch constructive counterexample. Inputs in W, A, ohm."""
import math
from .bounds import write

V=230.
R=.02
X=.008
LIMIT=100.
H=92*V
L=88*V


def power(i):
    return i*(math.sqrt(V**2-(X*i)**2)-R*i)


def current(p):
    if not 0<=p<=power(110):
        raise ValueError("Outside verified interval")
    lo,hi=0.,110.
    for _ in range(60):
        m=(lo+hi)/2
        if power(m)<p:
            lo=m
        else:
            hi=m
    return (lo+hi)/2


EPS_A=(current(H)-current(L))/2


def point(z,rho):
    if not L/V<=z<=H/V or not 0<=rho<=.07:
        raise ValueError("Outside the family")
    w=1+rho
    light=L*w
    # At zero radius the two limits coincide exactly by definition of EPS_A.
    heavy=H if rho==0 else min(H*w,power(current(light)+2*EPS_A))
    neutral=z*V*w
    physical=power(LIMIT)-neutral
    measured=power(LIMIT)-max(neutral,heavy)
    return dict(z=z,rho=rho,full_W=physical,info_W=measured,loss_W=physical-measured,
                eta=1-measured/physical,light_W=light,heavy_W=heavy,
                balanced_W=neutral,eps_A=EPS_A)


if __name__=="__main__":
    write("counterexample.csv",[point(z,k/1000) for z in [90.,91.8] for k in range(71)])
