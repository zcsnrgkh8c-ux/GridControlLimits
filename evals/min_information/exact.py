"""Exact one-shot worst-case capacity for a symmetric two-bus example. SI units."""
from itertools import product,combinations
from pathlib import Path
import csv,json
import numpy as np

E=230.
I=80.
X_R=.4
LOW=2300.
EPS=.002
PH="ABC"
OUT=Path(__file__).resolve().parents[2]/"outputs"/"information-20261217"
SOURCES={"I":[11500.,LOW,LOW],"II":[LOW,6900.,6900.]}


def states(group):
    return np.stack([np.roll(SOURCES[group],i) for i in range(3)])


def voltage(r,p):
    # |E|² = (v+RP/v)² + (XP/v)², unity power factor, high-voltage branch
    z=E**2-2*r*p
    disc=z*z-4*(r*r+(r*X_R)**2)*p**2
    if np.min(disc)<0:
        raise ValueError("No high-voltage solution")
    return np.sqrt((z+np.sqrt(disc))/2)


def ceiling(r):
    v=np.sqrt(E**2-(X_R*r*I)**2)-r*I
    if v<.95*E or r<0:
        raise ValueError("Thermal-only formula outside validated domain")
    return I*v


def codebook_size(allowed):
    """Unrestricted encoder observing the true state. None means infeasible."""
    for n in range(1,allowed.shape[1]+1):
        for subset in combinations(range(allowed.shape[1]),n):
            if allowed[:,subset].any(1).all():
                return n
    return None


def messages(y,err,tests):
    # All tests use one analog sample per phase. 'High' includes equality.
    for bits in product((0,1),repeat=len(tests)):
        feasible=[]
        for i,row in enumerate(y):
            lo=row-err
            hi=row+err
            for (a,t),b in zip(tests,bits):
                if b:
                    lo[a]=max(lo[a],t)
                else:
                    hi[a]=min(hi[a],np.nextafter(t,-np.inf))
            if np.all(lo<=hi):
                feasible.append(i)
        if feasible:
            yield bits,feasible


def certified(cap,y,err,tests):
    cells=[]
    for bits,hidden in messages(y,err,tests):
        worst=cap[hidden].min(0)
        a=int(worst.argmax())
        cells.append(dict(bits=bits,possible=hidden,action=PH[a],limit=float(worst[a])))
    return min(c["limit"] for c in cells),cells


def best(cap,y,err,budget):
    """Enumerate all useful phase separators in the two-level case."""
    tests=[(a,float((y[:,a].max()+y[:,a].min())/2)) for a in range(3)]
    choices=[]
    for b in range(budget+1):
        for t in combinations(tests,b):
            limit,cells=certified(cap,y,err,t)
            choices.append((limit,t,cells))
    return max(choices,key=lambda q:q[0])


def analytic(group,r,eps):
    p=states(group)
    cap=ceiling(r)-p
    y=voltage(r,p)/E
    gap=float(np.ptp(y[:,0]))
    base=float(cap.min(0).max())
    full=float(cap.max(1).min())
    cb=codebook_size(cap>=12000)
    bits=1 if group=="I" else 2
    assert cb and (cb-1).bit_length()==bits
    values=[]
    for b in (0,1,2):
        # Closed intervals overlap at equality. Never infer a bit from contact.
        values.append(full if b>=bits and gap>2*eps else base)
    return dict(group=group,r=r,eps=eps,gap=gap,none=base,one=values[1],two=values[2],
                full=full,raw_voltage=full if gap>2*eps else base,
                min_voltage_bits=bits if gap>2*eps else "impossible",
                ideal_messages=cb,ideal_bits=bits,
                current_gap=float(np.ptp((p/voltage(r,p))[:,0])))


def critical(group,eps):
    a,b=.0,.13
    def gap(r):
        return float(np.ptp(voltage(r,states(group)[:,0]))/E)
    if gap(b)<=2*eps:
        return None
    for _ in range(65):
        m=(a+b)/2
        if gap(m)>2*eps:
            b=m
        else:
            a=m
    return (a+b)/2


def main():
    rows=[];examples=[]
    for group in SOURCES:
        for i in range(5,131):
            r=i/1000
            p=states(group)
            cap=ceiling(r)-p
            y=voltage(r,p)/E
            for eps in (0.,.001,.002,.003,.005):
                row=analytic(group,r,eps)
                rows.append(row)
                limits=[best(cap,y,eps,b) for b in range(3)]
                np.testing.assert_allclose([v[0] for v in limits],
                    [row[k] for k in ("none","one","two")],atol=1e-7,rtol=0)
                current=best(cap,p/voltage(r,p),1.,row["ideal_bits"])[0]
                assert abs(current-row["full"])<1e-7
                if eps==EPS and i in (10,50):
                    examples.append(dict(row,allowed=[[PH[a] for a in np.flatnonzero(s>=12000)] for s in cap],
                        voltage_table=y.tolist(),current_limit=current,optimal=limits))
    with (OUT/"sweep.csv").open("w",encoding="utf-8-sig",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    report=dict(examples=examples,thresholds={g:critical(g,EPS) for g in SOURCES},rows=len(rows))
    (OUT/"exact.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report["thresholds"],len(rows))
    for e in examples:
        print(e["group"],e["r"],e["allowed"],e["gap"],e["none"],e["one"],e["two"],e["full"])


if __name__=="__main__":
    main()
