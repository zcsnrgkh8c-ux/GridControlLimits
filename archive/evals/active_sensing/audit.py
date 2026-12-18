"""Full packet and score replay, including actual sensor realizations."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import numpy as np

from evals.phase_jepa.data import PHASES,ACCEPT,digest,read,key,cells_for
from evals.constraint_regions import dataset as old
from .build import load,raw_blocks,write,build_group
from .evaluate import fixed_policy,evaluate
from .grids import OUT,DESIGN
from .models import MODELS
from .risk import TRAIN,WEIGHTS,fit,predictions


def replay_sensor(before,policy):
    sensor=policy["sensor"]
    cut=policy["cut"]
    if (sensor is None)!=(cut is None):
        raise ValueError("Invalid sensor realization")
    buckets=defaultdict(list)
    heads=[]
    for h,o in enumerate(before):
        head=tuple(round(o[k]/d) for k,d in zip(("p","q","head_v"),(5,5,.001)))
        heads.append(head)
        buckets[head,cut is not None and o["vabc"][sensor]>=cut].append(h)
    if sorted(buckets.values())!=policy["cells"]:
        raise ValueError("Physical sensor threshold disagrees with cells")
    bits=[int(any(heads[h]==heads[k] and not any(h in c and k in c for c in policy["cells"])
                  for k in range(3))) for h in range(3)]
    if bits!=policy["bits"] or np.mean(bits)!=policy["bit_cost"]:
        raise ValueError("Information cost mismatch")


def calibration_check():
    meta,data=load("cal")
    with np.load(WEIGHTS,allow_pickle=False) as f:
        coef=f["coef"]
    np.testing.assert_allclose(coef,fit(),atol=1e-7,rtol=1e-7)
    data.update(predictions(meta,data,coef))
    labels=data["common"].all(-1)
    # Recount the thresholds by literally repeating each compatible hidden state.
    for model in (*MODELS,"guard"):
        score=data["score_"+model].min(-1)
        values=[]
        weights=[]
        for g in meta["groups"]:
            rows=[p["start"]+i for p in g["policies"] for i,c in enumerate(p["cells"]) for _ in c]
            v=score[rows][labels[rows]]
            values.extend(v)
            weights.extend([1/len(v)]*len(v))
        values=np.array(values)
        weights=np.array(weights)
        cut=(read(OUT/"risk.json")["guard_cut"] if model=="guard"
             else read(OUT/"calibration.json")[model]["cutoff"])
        if (not np.isfinite(values).all() or not (values==cut).any() or
            weights[values>=cut].sum()<.95*weights.sum()-1e-10 or
            weights[values>cut].sum()>=.95*weights.sum()+1e-10):
            raise ValueError(("Calibration failure",model))


def audit_split(split):
    meta,data=load(split)
    if split=="fresh_risk":
        from .simulate import raw
        source=list(raw())
    elif split=="fresh":
        from evals.graph_regions.simulate import raw
        source=list(raw())
    else:
        source=list(old.raw(split))
    keys=[key(b) for b in source]
    blocks=list(raw_blocks(split))
    eligible={key(b) for b in blocks}
    excluded=[]
    for b in source:
        if key(b) in eligible:
            continue
        states=b["states"].values()
        before=[s["before"]["grade"] for s in states]
        unknown=sum(o["grade"]=="UNKNOWN" for s in states for row in s.get("after",{}).values() for o in row.values())
        why="before" if not set(before)<=ACCEPT else "unknown" if unknown else "other_constraint"
        excluded.append(dict(key=key(b),before=before,reason=why,unknown=unknown))
    if len(set(keys))!=len(source) or len(blocks)+len(excluded)!=len(source):
        raise ValueError("Missing or duplicate group")
    if split=="fresh_risk" and (len(source)!=192 or {k[0] for k in eligible}!=set(DESIGN)):
        raise ValueError("Missing holdout topology")
    count=0
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs=((i,split,b) for i,b in enumerate(blocks))
        for i,(g,b,r) in enumerate(zip(meta["groups"],blocks,pool.map(build_group,jobs),strict=True)):
            if i!=g["state_index"] or tuple(g["key"])!=key(b) or r["spread_sensor"]!=g["spread_sensor"]:
                raise ValueError("Packet key or state order mismatch")
            before=[b["states"][s]["before"] for s in PHASES]
            np.testing.assert_array_equal(data["state"][i],r["state_safe"])
            for sensor in range(3):
                p=fixed_policy(g,sensor)
                if p["sensor"] not in (None,sensor):
                    raise ValueError("Wrong requested sensor")
                replay_sensor(before,p)
                if sensor==0 and p["cells"]!=[list(c) for c in cells_for(before)]:
                    raise ValueError("Fixed A no longer reproduces")
            for p,row in zip(g["policies"],r["rows"],strict=True):
                replay_sensor(before,p)
                for impl in p["implementations"]:
                    replay_sensor(before,{**p,**impl})
                stop=count+len(p["cells"])
                if p!=dict(row["policy"],start=count,stop=stop):
                    raise ValueError("Partition or offset drift")
                np.testing.assert_array_equal(data["common"][count:stop],row["common"])
                for name in MODELS:
                    a=data["score_"+name][count:stop]
                    if not np.isfinite(a).all():
                        raise ValueError("Non-finite score")
                    np.testing.assert_array_equal(a,row["scores"][name])
                count=stop
    if count!=meta["rows"]:
        raise ValueError("Packet tail mismatch")
    return dict(groups=len(blocks),raw=len(source),rebuilt_rows=count,excluded=excluded)


def audit():
    from .freeze import verify
    verify()
    calibration_check()
    splits={}
    for s in ("cal",*TRAIN,"fresh_risk"):
        splits[s]=audit_split(s)
        if s in ("cal","fresh_risk"):
            result,records=evaluate(s,save=False)
            if result!=read(OUT/(s+"_results.json")):
                raise ValueError("Metric or interval drift")
            with (OUT/(s+"_blocks.csv")).open(encoding="utf-8-sig",newline="") as f:
                for saved,r in zip(csv.DictReader(f),records,strict=True):
                    if any(v!=("" if r[k] is None else str(r[k])) for k,v in saved.items()):
                        raise ValueError("Saved policy trace differs")
        print(s,len(splits[s]["excluded"]),"excluded",flush=True)
    write(OUT/"audit.json",dict(status="passed",lock=digest(OUT/"lock.json"),splits=splits))
    print("Risk audit passed")


if __name__=="__main__":
    audit()
