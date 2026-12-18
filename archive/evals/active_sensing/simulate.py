"""Independent OpenDSS labels for fresh_risk; never used to choose a measurement."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os

from voltpilot.engine import OpenDSSEngine, _get_dss_on_worker, _run_on_dss_thread
from voltpilot.feeders.registry import get_feeder_spec, register_custom_feeder
from voltpilot.schemas import DERModification
from voltpilot.standards import load_standard_profile
from evals.phase_jepa.data import ACCEPT,PHASES,POWERS,digest,read
from .grids import OUT,jobs as design_jobs,specs

BUILTIN={"cn_10kv_demo","ieee13","ieee34","ieee123"}


def simulate_one(job,powers=POWERS):
    name,bus,scale,existing=job
    if name in BUILTIN:
        spec=get_feeder_spec(name)
    else:
        spec=register_custom_feeder(staging_root=OUT/"staging"/str(os.getpid()),**specs(name))
    std=load_standard_profile(spec.default_standard)
    engine=OpenDSSEngine()

    def point(hidden,kw=None,action=None):
        loads=[("existing",hidden,existing)]
        if kw is not None:
            loads.append(("added",action,kw))
        mods=[DERModification(bus=bus,der_type="ev",name=tag,kw=p/scale,phases=1,
                              node_phase=PHASES.index(phase)+1) for tag,phase,p in loads]
        snap=engine.run_power_flow(name,std,scale,mods,save_snapshot=False)
        circuit=_get_dss_on_worker().DSS.ActiveCircuit
        if not snap.converged or circuit.Solution.ControlIterations>=circuit.Solution.MaxControlIterations:
            return dict(grade="UNKNOWN",reason="solve")
        for tag,phase,p in loads:
            element="Load."+tag
            circuit.SetActiveElement(element)
            if circuit.ActiveCktElement.Name.lower()!=element.lower():
                raise RuntimeError("Active element mismatch")
            actual=float(sum(circuit.ActiveCktElement.Powers[::2]))
            if not abs(actual-p)<=max(.1,.005*p):
                return dict(grade="UNKNOWN",reason=tag+"_kw")
        m=snap.metrics
        result=dict(grade=snap.compliance.grade,
                    vmin=m.v_min_pu,vmax=m.v_max_pu,line_pct=m.max_line_loading_pct,
                    unbalance_pct=m.max_unbalance_pct,sub_pct=m.substation_loading_pct,
                    reverse_pct=m.reverse_loading_pct)
        if kw is None:
            circuit.SetActiveBus(bus)
            voltages=dict(zip(circuit.ActiveBus.Nodes,circuit.ActiveBus.puVmagAngle[::2]))
            head=next(b for b in snap.bus_voltages if b.bus.lower() in
                      ("a0","g0","n0","sourcebus","b0_sub","b0","src_110"))
            result.update(p=m.substation_p_kw,q=m.substation_q_kvar,head_v=head.v_mean_pu,
                          vabc=[round(float(voltages[j]),8) for j in (1,2,3)])
        return result

    def run():
        states={phase:{"before":point(phase)} for phase in PHASES}
        if all(row["before"]["grade"] in ACCEPT for row in states.values()):
            for hidden in PHASES:
                states[hidden]["after"]={str(p):{a:point(hidden,p,a) for a in PHASES} for p in powers}
        return states

    return dict(feeder=name,bus=bus,scale=scale,existing_kw=existing,profile=std.id,
                states=_run_on_dss_thread(run))


def raw():
    folder=OUT/"fresh_risk"
    manifest=read(folder/"manifest.json")
    for item,expected in zip(manifest["files"],design_jobs(),strict=True):
        path=folder/item["name"]
        if digest(path)!=item["sha256"]:
            raise RuntimeError("Changed active data block "+item["name"])
        block=read(path)
        from evals.phase_jepa.data import key
        if key(block)!=tuple(expected):
            raise ValueError("Missing, duplicate or reordered simulation")
        yield block


def simulate_all(workers=5):
    from .freeze import verify
    verify()
    folder=OUT/"fresh_risk"
    if folder.exists():
        raise RuntimeError("fresh_risk labels already exist")
    folder.mkdir()
    jobs=list(design_jobs())
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,block in enumerate(pool.map(simulate_one,jobs),1):
            results.append(block)
            if i%16==0:
                print("labeled",i,"of",len(jobs),flush=True)
    files=[]
    for i,block in enumerate(results):
        path=folder/f"{block['feeder']}_{i:03d}.json"
        path.write_text(json.dumps(block,separators=(",",":"),allow_nan=False),encoding="utf8")
        files.append(dict(name=path.name,sha256=digest(path)))
    (folder/"manifest.json").write_text(json.dumps(dict(files=files),indent=2),encoding="utf8")
    print("saved",len(files),"fresh_risk groups")


if __name__=="__main__":
    simulate_all()
