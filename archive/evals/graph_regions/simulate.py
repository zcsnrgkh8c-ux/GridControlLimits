"""Independent OpenDSS labels for the new circuits. Requires frozen models and cutoffs."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np

from voltpilot.engine import OpenDSSEngine, _get_dss_on_worker, _run_on_dss_thread
from evals.phase_jepa.data import PHASES, ACCEPT, POWERS, digest, read, key, encode
from evals.constraint_regions.network import satisfies
from evals.constraint_regions.train import write
from .grids import OUT, specs, DESIGN, jobs
from .physics import grid,ev

DIR=OUT/"fresh"


def simulate(job,powers=POWERS):
    name,bus,scale,kw=job
    engine=OpenDSSEngine()
    std=grid("fresh",name)

    def point(h,power=None,act=None):
        mods=[ev(bus,scale,kw,h)]
        if power is not None:
            mods.append(ev(bus,scale,power,act,"added"))
        snap=engine.run_power_flow(name,std,scale,mods,save_snapshot=False)
        c=_get_dss_on_worker().DSS.ActiveCircuit
        if not snap.converged or c.Solution.ControlIterations>=c.Solution.MaxControlIterations:
            return dict(grade="UNKNOWN",reason="unsolved")
        for mod in mods:
            tag="load."+mod.name
            c.SetActiveElement(tag)
            if c.ActiveCktElement.Name.lower()!=tag:
                raise RuntimeError("Load mismatch")
            target=mod.kw*scale
            actual=sum(c.ActiveCktElement.Powers[::2])
            if not abs(actual-target)<=max(.1,.005*target):
                return dict(grade="UNKNOWN",reason="terminal_power")
        m=snap.metrics
        result=dict(grade=snap.compliance.grade,vmin=m.v_min_pu,vmax=m.v_max_pu,
                    unbalance_pct=m.max_unbalance_pct,line_pct=m.max_line_loading_pct,
                    line=m.max_line_name,neg_bus=m.max_unbalance_bus,
                    sub_pct=m.substation_loading_pct,reverse_pct=m.reverse_loading_pct)
        if power is None:
            head=next(b for b in snap.bus_voltages if b.bus.lower()=="g0")
            c.SetActiveBus(bus)
            phases=dict(zip(c.ActiveBus.Nodes,c.ActiveBus.puVmagAngle[::2]))
            result.update(p=m.substation_p_kw,q=m.substation_q_kvar,head_v=head.v_mean_pu,
                          vabc=[round(float(phases[j]),8) for j in (1,2,3)])
        return result

    def run():
        states={h:{"before":point(h)} for h in PHASES}
        if all(x["before"]["grade"] in ACCEPT for x in states.values()):
            for h in PHASES:
                states[h]["after"]={str(p):{a:point(h,p,a) for a in PHASES} for p in powers}
        return states

    return dict(feeder=name,bus=bus,scale=scale,existing_kw=kw,profile=std.id,states=_run_on_dss_thread(run))


def filename(job):
    f,b,s,k=job
    return f"{f}_{b}_{round(s*100)}_{k}.json"


def save(job):
    path=DIR/filename(job)
    block=simulate(job)
    path.write_text(json.dumps(block,separators=(",",":"),allow_nan=False),encoding="utf-8")
    return path.name,digest(path)


def raw():
    info=read(DIR/"manifest.json")
    if info["lock"]!=digest(OUT/"lock.json"):
        raise RuntimeError("Wrong model freeze")
    for name in DESIGN:
        if (DIR/(name+".dss")).read_text(encoding="utf-8")!=specs(name)["master_dss_content"]:
            raise RuntimeError("Circuit differs from specification")
    for job in jobs():
        file=DIR/filename(job)
        if digest(file)!=info["hashes"][file.name]:
            raise RuntimeError("Unexpected label change")
        b=read(file)
        if key(b)!=job:
            raise RuntimeError("Unexpected case")
        yield b


def load():
    panels,excluded=[],[]
    for b in raw():
        pre=[b["states"][h]["before"]["grade"] for h in PHASES]
        if "UNKNOWN" in pre:
            raise ValueError(("Initial unknown",key(b)))
        if not set(pre)<=ACCEPT:
            excluded.append(dict(key=key(b),before=pre))
            continue
        p=encode(b)
        if not np.array_equal(satisfies(p.future).all(-1),p.allowed):
            raise ValueError(("Unrepresented bottleneck",key(b)))
        panels.append(p)
    return panels,excluded


def main():
    from .train import verify
    verify()
    DIR.mkdir(exist_ok=True)
    tag=DIR/"model_sha256.txt"
    identity=digest(OUT/"lock.json")
    if tag.exists() and tag.read_text().strip()!=identity:
        raise RuntimeError("Do not merge panels")
    tag.write_text(identity+"\n")
    for name in DESIGN:
        (DIR/(name+".dss")).write_text(specs(name)["master_dss_content"],encoding="utf-8")
    pending=[]
    files={}
    for job in jobs():
        file=DIR/filename(job)
        if file.exists():
            if key(read(file))!=job:
                raise RuntimeError("Unexpected shard")
            files[file.name]=digest(file)
        else:
            pending.append(job)
    with ProcessPoolExecutor(max_workers=9) as pool:
        for name,sha in pool.map(save,pending):
            files[name]=sha
            if not len(files)%32:
                print(len(files),"of",len(list(jobs())),flush=True)
    manifest=DIR/"manifest.json"
    record=dict(lock=identity,hashes=files)
    if manifest.exists() and read(manifest)!=record:
        raise RuntimeError("Saved results differ")
    write(manifest,record)


if __name__=="__main__":
    main()
