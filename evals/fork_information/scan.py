"""Reproducible main sweep, threshold certificates, independent message enumeration."""
import json,csv
import numpy as np
from .network import OUT,ERR,POINTS,RANGE,E,loads,flow,continuous,discrete,crossing,gap
from .certificates import analog,one_bit,min_bits,regions,check_code,brute_analog,thresholds,witnesses


def evaluate(cap,y,error,verify=False):
    ideal=float(cap.max(1).min())
    base=float(cap.min(0).max())
    raw,cert=analog(cap,y,error)
    one,policy=one_bit(cap,y,error)
    target=cap>=12000
    bits,code=min_bits(target,y,error)
    if verify:
        if bits is not None and not check_code(target,y,error,code):
            raise ValueError("Code certificate failed")
        by_regions=[min(float(cap[s].min(0).max()) for _,s in regions(y,error,[test]))
                    for test in thresholds(y,error)]
        np.testing.assert_allclose(max([base]+by_regions),one,rtol=0,atol=1e-6)
        np.testing.assert_allclose(brute_analog(cap,y,error),raw,rtol=0,atol=1e-6)
    if (bits is None)!=(raw<12000) or (bits==1)!=(base<12000<=one):
        raise ValueError("Inconsistent certificates")
    return dict(none=base,full=ideal,analog=raw,one=one,bits=bits,code=code,policy=policy,certificate=cert)


def sensors(v,i):
    return dict(F=(abs(v[:,0])/E,ERR),L=(abs(v[:,1])/E,ERR),N=(abs(v[:,2])/E,ERR),
                current=(abs(i[:,1]),1.))


def sweep():
    p=loads()
    rows=[]
    for r in RANGE:
        v,i=flow(p,r)
        cap=continuous(p,r)
        if not np.array_equal(cap>=12000,~np.eye(3,dtype=bool)):
            raise ValueError("Unexpected action pattern")
        row=dict(r=r,gap=gap(r))
        for k,(y,err) in sensors(v,i).items():
            z=evaluate(cap,y,err,True)
            row.update(none=z["none"],full=z["full"])
            row[k+"_one"]=z["one"]
            row[k+"_analog"]=z["analog"]
            row[k+"_bits"]=z["bits"] if z["bits"] is not None else "impossible"
            if k=="L":
                expected=z["full"] if abs(row["gap"])>2*err else z["none"]
                np.testing.assert_allclose([z["one"],z["analog"]],expected,rtol=0,atol=1e-5)
        rows.append(row)
    with (OUT/"sweep.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def controls():
    runs=[]
    for case in ("main","ideal_source","flat","same","independent","pf98","vuf2"):
        p=loads(case if case in ("flat","same","independent") else "anti")
        rs=0. if case=="ideal_source" else .025
        pf=.98 if case=="pf98" else 1.
        for r in POINTS:
            v,i=flow(p,r,rs,pf)
            grid,reentry=discrete(p,r,rs,pf,case=="vuf2")
            cap=continuous(p,r) if case=="main" else grid
            if case=="main":
                np.testing.assert_array_equal(np.floor(cap/25)*25,grid)
            measurements=sensors(v,i)
            result={k:evaluate(cap,y,err,True) for k,(y,err) in measurements.items()}
            joint=abs(v[:,:2]).reshape(len(p),-1)/E
            result["F+L"]=evaluate(cap,joint,ERR)
            runs.append(dict(case=case,r=r,cap=cap.tolist(),reentry=reentry,pre_pu=(abs(v)/E).tolist(),
                             incompatible=witnesses(cap>=12000),sensors=result))
    return runs


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    roots=[crossing(t) for t in (2*ERR,0,-2*ERR)]
    rows=sweep()
    scenarios=controls()
    summary=dict(roots=roots,grid=len(rows),scenarios=scenarios,
                 decreasing=bool(np.all(np.diff([r["gap"] for r in rows])<0)),
                 min_F_span=min(np.ptp(abs(flow(loads(),r)[0][0,0])/E) for r in RANGE))
    (OUT/"findings.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf8")
    print(roots,summary["min_F_span"])
    for x in scenarios:
        print(x["case"],x["r"],x["reentry"],*[v["bits"] for v in x["sensors"].values()],
              *[round(x["sensors"]["L"][k]) for k in ("none","one","analog","full")])


if __name__=="__main__":
    main()
