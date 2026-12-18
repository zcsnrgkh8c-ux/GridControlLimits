"""Generate two additional synthetic test-only circuits in isolated processes."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

from voltpilot.engine import OpenDSSEngine, _get_dss_on_worker, _run_on_dss_thread
from voltpilot.feeders.registry import register_custom_feeder
from voltpilot.schemas import DERModification
from .data import OUT, PHASES, POWERS, digest

TEST = ("fork10", "tree416")
TARGETS = {"fork10": ("n5", "n7", "n10", "n12"), "tree416": ("n4", "n7", "n9", "n13")}


def circuit(name):
    """Independent synthetic topologies, fixed explicitly before scoring."""
    if name == "fork10":
        kv, hz = 10, 50
        lines = [(0,1.8), (1,1.6), (2,2), (3,2.1), (4,2.7), (3,2.2),
                 (6,3.0), (1,2.4), (8,2.3), (9,2.1), (8,2.1), (11,3.6)]
        supply = "New Circuit.fork10 basekv=10 pu=1.016 bus1=n0 mvasc3=300 mvasc1=250"
        code = "r1=0.42 x1=0.33 r0=0.71 x0=1.08 c1=10 c0=4 normamps=215"
        powers = [155, 123, 110, 95, 160, 87, 120, 96, 130, 94, 115, 105]
        asymmetric = [(5,1,48), (6,3,62), (7,2,80), (9,2,56), (10,1,48), (12,3,74)]
    else:
        kv, hz = 4.16, 60
        lines = [(0,.35), (1,.41), (2,.38), (3,.50), (1,.46), (5,.42), (6,.52),
                 (2,.34), (8,.72), (5,.32), (10,.29), (11,.34), (12,.39)]
        supply = """New Circuit.tree416 basekv=69 pu=1.00 bus1=src_110 mvasc3=800 mvasc1=600
New Transformer.station phases=3 windings=2 xhl=4.5 %loadloss=0.5
~ wdg=1 bus=src_110 conn=delta kv=69 kva=4000
~ wdg=2 bus=n0 conn=wye kv=4.16 kva=4000 tap=1.01875 numtaps=32 mintap=0.9 maxtap=1.1
New RegControl.reg transformer=station winding=2 vreg=122.2 band=2.2 ptratio=20.014"""
        code = "r1=0.295 x1=0.39 r0=0.60 x0=1.05 c1=11 c0=4 normamps=290"
        powers = [110, 94, 78, 109, 120, 125, 87, 90, 84, 49, 95, 68, 78]
        asymmetric = [(3,2,48), (4,3,52), (7,1,77), (8,3,52), (9,2,69), (12,1,58), (13,2,58)]
    body = ["Clear", f"Set DefaultBaseFrequency={hz}", supply,
            "New LineCode.rad nphases=3 units=km " + code]
    for i, (parent, length) in enumerate(lines, 1):
        body.append(f"New Line.f{i} bus1=n{parent} bus2=n{i} phases=3 linecode=rad length={length} units=km")
        body.append(f"New Load.base{i} bus1=n{i} phases=3 conn=wye kv={kv} kw={powers[i-1]} pf=0.94")
    for i, phase, kw in asymmetric:
        body.append(f"New Load.side{i} bus1=n{i}.{phase} phases=1 conn=wye kv={kv/3**.5:.7f} kw={kw} pf=0.93")
    body += ["New EnergyMeter.head element=Line.f1 terminal=1",
             "Set VoltageBases=[10]" if hz == 50 else "Set VoltageBases=[69,4.16]",
             "CalcVoltageBases", "Solve"]
    return "\n".join(body) + "\n", kv, hz


@lru_cache(maxsize=None)
def setup(name):
    import os
    content, kv, hz = circuit(name)
    return register_custom_feeder(
        name, content, OUT / "circuits" / str(os.getpid()), nominal_kv=kv, frequency_hz=hz,
        substation_rated_kva=4000, recommended_der_buses=TARGETS[name],
        default_standard="cn_dlt2041_2025" if hz == 50 else "us_ansi_c84_1")


def generate(job):
    name, bus, scale, kw = job
    spec = setup(name)
    engine = OpenDSSEngine()

    def solve(hidden, p=None, action=None):
        pairs = [("existing", kw, hidden)]
        if p is not None:
            pairs.append(("added", p, action))
        mods = [DERModification(bus=bus, name=tag, der_type="ev", kw=value/scale,
                                phases=1, node_phase=PHASES.index(a)+1) for tag,value,a in pairs]
        snap = engine.run_power_flow(name, spec.default_standard, scale, mods, save_snapshot=False)
        ckt = _get_dss_on_worker().DSS.ActiveCircuit
        if not snap.converged or ckt.Solution.ControlIterations >= ckt.Solution.MaxControlIterations:
            return dict(grade="UNKNOWN", reason="solve")
        for tag, value, _ in pairs:
            ckt.SetActiveElement("Load." + tag)
            if ckt.ActiveCktElement.Name.lower() != "load." + tag:
                raise RuntimeError("Missing EV")
            actual = sum(ckt.ActiveCktElement.Powers[::2])
            if not abs(actual-value) <= max(.1, .005*value):
                return dict(grade="UNKNOWN", reason=tag+"_power")
        m = snap.metrics
        result = dict(grade=snap.compliance.grade, vmin=m.v_min_pu, vmax=m.v_max_pu,
                      line_pct=m.max_line_loading_pct, unbalance_pct=m.max_unbalance_pct)
        if p is None:
            head = next(v for v in snap.bus_voltages if v.bus.lower()=="n0")
            ckt.SetActiveBus(bus)
            v = dict(zip(ckt.ActiveBus.Nodes, ckt.ActiveBus.puVmagAngle[::2]))
            result.update(p=m.substation_p_kw, q=m.substation_q_kvar, head_v=head.v_mean_pu,
                          vabc=[round(float(v[i]),8) for i in (1,2,3)])
        return result

    def collect():
        return {s: dict(before=solve(s),after={str(p):{a:solve(s,p,a) for a in PHASES}
                                               for p in POWERS}) for s in PHASES}
    block = dict(feeder=name, bus=bus, scale=scale, existing_kw=kw, profile=spec.default_standard,
                 states=_run_on_dss_thread(collect))
    dst = OUT / "blind" / f"{name}_{bus}_{round(scale*100)}_{kw}.json"
    dst.write_text(json.dumps(block, separators=(",",":"), allow_nan=False),encoding="utf-8")
    return dst.name, digest(dst)


def main():
    target = OUT / "blind"
    target.mkdir(parents=True,exist_ok=False)
    jobs = [(f,b,s,k) for f in TEST for b,s,k in product(TARGETS[f],(.55,.95),(90,165))]
    for f in TEST:
        (target/(f+".dss")).write_text(circuit(f)[0],encoding="utf-8")
    with ProcessPoolExecutor(max_workers=5) as pool:
        hashes = dict(pool.map(generate, jobs))
    (target/"manifest.json").write_text(json.dumps(hashes,indent=2),encoding="utf-8")
    print("Generated",len(hashes),"test blocks; no training data written.")


if __name__=="__main__":
    main()
