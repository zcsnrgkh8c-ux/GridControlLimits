"""Independent forked trees, with four additional high-source feeders."""
import random
import math
from itertools import product
from evals.phase_jepa.data import ROOT
from evals.joint_sensing import grids as joint
from evals.active_sensing import grids as prior
from evals.graph_regions import grids as graph
from evals.constraint_regions.dataset import geometry

OUT=ROOT/"outputs"/"research-20261217-noisy"
DESIGN={k.replace("joint_","noise_"):v for k,v in joint.DESIGN.items()}
DESIGN.update({
    "noise_high_1":("mix",4.16,1.035,1.43,850,262,180,.112,.228,.33,1.20),
    "noise_high_2":("mix",4.16,1.037,1.72,900,265,191,.103,.246,.30,1.27),
    "noise_high_3":("seq",4.16,1.038,1.38,825,260,185,.101,.221,.32,1.18),
    "noise_high_4":("mix",4.16,1.039,1.32,795,275,196,.111,.217,.31,1.15),
})


def make_tree(j):
    rng=random.Random(845109+131*j)
    count=31+j
    trunk=3+j%3
    edges=[(a,a+1) for a in range(trunk)]
    tips=[]
    for k in range(3):
        start=trunk
        for _ in range(3):
            edges.append((start,len(edges)+1))
            start=len(edges)
        tips.extend([start,start])
    lengths=[2]*6
    for _ in range(count-len(edges)-sum(lengths)):
        lengths[rng.randrange(6)]+=1
    for i,length in enumerate(lengths):
        for _ in range(length):
            edges.append((tips[i],len(edges)+1))
            tips[i]=len(edges)
    return edges,tuple(sorted(rng.sample(tips,4)))


def shapes():
    previous=set(joint.shapes().values()) | set(geometry().values()) | set(graph.validate_shapes().values())
    previous.update(prior.validate_shapes().values())
    previous.update(prior._retrospective_shapes().values())
    previous.update(prior.signature(prior.make_tree(j,True)[0]) for j in range(12))
    result={}
    for j,name in enumerate(DESIGN):
        edges,tips=make_tree(j)
        if len(set(tips))!=4 or set(tips)&{a for a,b in edges}:
            raise ValueError("Not four leaves")
        result[name]=prior.signature(edges)
    if len(set(result.values()))!=16 or previous.intersection(result.values()):
        raise ValueError("Topology overlap")
    return result


def specs(name):
    """Build an OpenDSS specification without staging, registering or solving it."""
    if name not in DESIGN:
        raise KeyError("Unknown noisy feeder: " + name)
    j = list(DESIGN).index(name)
    family, kv, pu, km, total, trunk, lateral, r, x, r0, x0 = DESIGN[name]
    rng = random.Random(61237 + 43 * j)
    edges, buses = make_tree(j)
    depths = {0: 0}
    for u, v in edges:
        depths[v] = depths[u] + 1
    target = sum(depths[t] for t in buses) / 4
    sizes = [rng.uniform(.28, 1.65) for _ in edges]
    freq = 60 if kv < 5 else 50
    rows = [
        "Clear",
        f"Set DefaultBaseFrequency={freq}",
        f"New Circuit.{name} basekv={kv} pu={pu} bus1=a0 mvasc3=315 mvasc1=265",
    ]
    for i, (u, v) in enumerate(edges):
        factor = rng.uniform(.82, 1.19)
        length = km / target * rng.uniform(.74, 1.24)
        amp = (trunk if u == 0 else max(trunk * .84, lateral) if depths[u] == 1 else lateral)
        amp *= rng.uniform(.91, 1.13)
        rows.append(
            f"New Line.edge{v} phases=3 bus1=a{u} bus2=a{v} length={length:.7f} units=km "
            f"r1={r * factor:.7f} x1={x * factor:.7f} r0={r0 * factor:.7f} "
            f"x0={x0 * factor:.7f} c1=9 c0=4 normamps={amp:.5f}"
        )
        single = rng.randrange(1, 4)
        frac = rng.uniform(.17, .39) if family == "seq" else rng.uniform(.07, .32)
        power = total * sizes[i] / sum(sizes)
        rows.extend((
            f"New Load.three{v} bus1=a{v} phases=3 conn=wye kv={kv} "
            f"kw={power * (1 - frac):.5f} pf=.956",
            f"New Load.one{v} bus1=a{v}.{single} phases=1 conn=wye "
            f"kv={kv / math.sqrt(3):.7f} kw={power * frac:.5f} pf=.967",
        ))
    rows.extend((
        "New EnergyMeter.head element=Line.edge1 terminal=1",
        f"Set VoltageBases=[{kv}]",
        "CalcVoltageBases",
        "Solve",
    ))
    return dict(
        feeder_id=name,
        master_dss_content="\n".join(rows) + "\n",
        nominal_kv=kv,
        frequency_hz=freq,
        substation_rated_kva=5000,
        default_standard="cn_dlt2041_2025" if freq == 50 else "us_ansi_c84_1",
        recommended_der_buses=tuple(f"a{i}" for i in buses),
    )


def jobs():
    """256 locked condition keys; this function never creates labels."""
    for name in DESIGN:
        buses = specs(name)["recommended_der_buses"]
        for bus, scale, kw in product(buses, (.48, .82), (90, 155)):
            yield name, bus, scale, kw
