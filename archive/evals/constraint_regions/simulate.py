"""Create independent pre-action and counterfactual snapshots in worker processes."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import argparse
import json
import os
from pathlib import Path

from voltpilot.engine import OpenDSSEngine, _run_on_dss_thread, _get_dss_on_worker
from voltpilot.schemas import DERModification
from voltpilot.standards import load_standard_profile
from voltpilot.feeders.registry import register_custom_feeder
from evals.phase_jepa.data import digest, PHASES, POWERS, ACCEPT
from .circuits import OUT, CONFIG, jobs, specs


@lru_cache(maxsize=None)
def register(split,name):
    reg = register_custom_feeder(staging_root=OUT/"staging"/str(os.getpid()),**specs(split,name))
    return load_standard_profile(reg.default_standard)


def generate(split, job, powers=POWERS):
    name,bus,scale,existing = job
    std = register(split,name)
    engine = OpenDSSEngine()

    def point(h,kw=None,a=None):
        loads = [("existing",h,existing)]
        if kw:
            loads.append(("added",a,kw))
        mods = [DERModification(bus=bus,der_type="ev",name=k,kw=p/scale,phases=1,
                                node_phase=PHASES.index(s)+1) for k,s,p in loads]
        snap = engine.run_power_flow(name,std,scale,mods,save_snapshot=False)
        c = _get_dss_on_worker().DSS.ActiveCircuit
        if not snap.converged or c.Solution.ControlIterations >= c.Solution.MaxControlIterations:
            return dict(grade="UNKNOWN",reason="solve")
        for tag,s,p in loads:
            c.SetActiveElement("Load."+tag)
            if c.ActiveCktElement.Name.lower()!="load."+tag:
                raise RuntimeError("Active element mismatch")
            actual = float(sum(c.ActiveCktElement.Powers[::2]))
            if not abs(actual-p)<=max(.1,.005*p):
                return dict(grade="UNKNOWN",reason=tag+"_kw")
        m = snap.metrics
        pt = dict(grade=snap.compliance.grade,vmin=m.v_min_pu,vmax=m.v_max_pu,
                  line_pct=m.max_line_loading_pct,unbalance_pct=m.max_unbalance_pct,
                  sub_pct=m.substation_loading_pct,reverse_pct=m.reverse_loading_pct)
        if kw is None:
            c.SetActiveBus(bus)
            v = dict(zip(c.ActiveBus.Nodes,c.ActiveBus.puVmagAngle[::2]))
            head = next(b for b in snap.bus_voltages if b.bus.lower()=="n0")
            pt.update(p=m.substation_p_kw,q=m.substation_q_kvar,head_v=head.v_mean_pu,
                      vabc=[round(float(v[j]),8) for j in (1,2,3)])
        return pt

    def run():
        states = {s:{"before":point(s)} for s in PHASES}
        if all(row["before"]["grade"] in ACCEPT for row in states.values()):
            for s in PHASES:
                states[s]["after"] = {str(p):{a:point(s,p,a) for a in PHASES} for p in powers}
        return states
    return dict(feeder=name,bus=bus,scale=scale,existing_kw=existing,profile=std.id,
                states=_run_on_dss_thread(run))


def save(task):
    split, (name,bus,scale,kw) = task
    data = generate(split,task[1])
    dst = OUT/split/f"{name}_{bus}_{round(100*scale)}_{kw}.json"
    dst.write_text(json.dumps(data,separators=(",",":"),allow_nan=False),encoding="utf8")
    return dst.name,digest(dst)


def build(split):
    folder = OUT/split
    if split=="test":
        from .train import check_lock
        check_lock()
    folder.mkdir(exist_ok=True,parents=True)
    signature = {k:digest(Path(__file__).parent/k) for k in ("circuits.py","simulate.py")}
    tag = folder/"generator.json"
    if tag.exists() and json.loads(tag.read_text())!=signature:
        raise ValueError("A different generator created this directory")
    tag.write_text(json.dumps(signature,indent=2),encoding="utf8")
    for f in CONFIG[split]:
        (folder/(f+".dss")).write_text(specs(split,f)["master_dss_content"],encoding="utf8")
    files = {}
    pending = []
    for job in jobs(split):
        f,b,s,k = job
        file = folder/f"{f}_{b}_{round(100*s)}_{k}.json"
        if file.exists():
            json.loads(file.read_text())
            files[file.name]=digest(file)
        else:
            pending.append((split,job))
    if pending:
        with ProcessPoolExecutor(max_workers=8) as pool:
            for name,hashval in pool.map(save,pending):
                files[name] = hashval
                if len(files)%32==0:
                    print(split,len(files),"blocks",flush=True)
    manifest = folder/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())!=files:
        raise RuntimeError("Archived panel changed")
    manifest.write_text(json.dumps(files,sort_keys=True,indent=2),encoding="utf-8")


if __name__=="__main__":
    args = argparse.ArgumentParser()
    args.add_argument("split",choices=list(CONFIG),nargs="+")
    for split in args.parse_args().split:
        build(split)
