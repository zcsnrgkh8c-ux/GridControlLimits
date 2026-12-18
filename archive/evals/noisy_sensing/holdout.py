"""Disjoint feeder simulations via the frozen OpenDSS worker and measurement adapters."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import numpy as np
from voltpilot.feeders.registry import register_custom_feeder
from evals.active_sensing import simulate,physics,build
from evals.active_sensing.packets import unrepresented_actions
from evals.phase_jepa.data import ACCEPT,PHASES,POWERS,key,digest,read
from evals.joint_sensing.holdout import exclusions
from .grids import OUT
from .response import estimate
from .grids import DESIGN,jobs,specs

RAW=OUT/"raw"


def register(name):
    # Only called in dedicated spawned child processes. The v2 adapters use their
    # registry lookup path for these pre-registered study feeders.
    if name not in simulate.BUILTIN:
        register_custom_feeder(staging_root=OUT/"staging"/str(os.getpid()),**specs(name))
        simulate.BUILTIN.add(name)
        physics.FEEDERS=(*physics.FEEDERS,name)


def solve(job):
    register(job[0])
    b=simulate.simulate_one(job)
    if key(b)!=job:
        raise ValueError("Wrong feeder response")
    return b


def packet(item):
    i,b=item
    register(b["feeder"])
    r=build.build_group((i,"fresh_risk",b))
    before=[b["states"][s]["before"] for s in PHASES]
    # Only the three pre-action hypotheses reach the independent correction.
    r["response"],r["change"]=estimate(key(b),b["profile"],before)
    return r


def simulate_all(workers=12):
    from .seal import verify
    verify()
    RAW.mkdir()
    files=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,b in enumerate(pool.map(solve,jobs())):
            path=RAW/f"{i:03d}.json"
            build.write(path,b)
            files.append(dict(name=path.name,sha256=digest(path)))
            if (i+1)%16==0:
                print("labeled",i+1,flush=True)
    build.write(RAW/"manifest.json",dict(lock=digest(OUT/"lock.json"),files=files))


def raw():
    m=read(RAW/"manifest.json")
    if m["lock"]!=digest(OUT/"lock.json"):
        raise ValueError("Wrong freeze")
    for entry,ident in zip(m["files"],jobs(),strict=True):
        path=RAW/entry["name"]
        if digest(path)!=entry["sha256"]:
            raise ValueError("Raw block changed")
        block=read(path)
        if key(block)!=ident:
            raise ValueError("Duplicate, missing or reordered group")
        yield block


def rebuild(workers=6):
    source={}
    excluded=[]
    for b in raw():
        why=exclusions(b)
        if why:
            excluded.append(why)
        else:
            source[key(b)]=b
    if len(source)+len(excluded)!=256 or {k[0] for k in source}!=set(DESIGN):
        raise RuntimeError("Insufficient holdout coverage")
    groups=[]
    values={k:[] for k in ["state","common",*("score_"+n for n in build.MODELS)]}
    offset=0
    values["response"]=[]
    values["change"]=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(packet,enumerate(source.values())):
            entries=[]
            for field in ("response","change"):
                values[field].append(r[field])
            for row in r["rows"]:
                end=offset+len(row["common"])
                entries.append(dict(row["policy"],start=offset,stop=end))
                values["common"].extend(row["common"])
                for mode in build.MODELS:
                    values["score_"+mode].extend(row["scores"][mode])
                offset=end
            groups.append(dict(key=list(r["key"]),profile=r["profile"],policies=entries,state_index=r["index"]))
            values["state"].append(r["state_safe"])
    return dict(groups=groups,rows=offset,excluded=excluded),{k:np.stack(v) for k,v in values.items()},source
