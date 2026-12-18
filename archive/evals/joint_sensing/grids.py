"""Unseen radial networks with a trunk and laterals attached to distinct spine nodes."""
from itertools import product
import math
import random

from evals.active_sensing import grids as prior
from evals.graph_regions import grids as graph
from evals.constraint_regions.dataset import geometry

DESIGN = {k.replace("risk_", "joint_"):v for k,v in prior.DESIGN.items()}


def make_tree(j):
    rng=random.Random(331820+137*j)
    count=28+j
    spine=7+j%4
    edges=[(i,i+1) for i in range(spine)]
    roots=rng.sample(range(1,spine),6)
    lengths=[2]*6
    for _ in range(count-spine-sum(lengths)):
        lengths[rng.randrange(6)]+=1
    tips=[spine]
    for u,length in zip(roots,lengths,strict=True):
        for _ in range(length):
            v=len(edges)+1
            edges.append((u,v))
            u=v
        tips.append(u)
    return edges,tuple(sorted(rng.sample(tips,4)))


def shapes():
    previous=set(geometry().values()) | set(graph.validate_shapes().values())
    previous.update(prior.validate_shapes().values())
    previous.update(prior._retrospective_shapes().values())
    previous.update(prior.signature(prior.make_tree(j,True)[0]) for j in range(12))
    result={}
    for j,name in enumerate(DESIGN):
        edges,tips=make_tree(j)
        if len(set(tips))!=4 or set(tips)&{a for a,b in edges}:
            raise ValueError("Not four leaves")
        result[name]=prior.signature(edges)
    if len(set(result.values()))!=12 or previous.intersection(result.values()):
        raise ValueError("Topology overlap")
    return result


def specs(name):
    """Build an OpenDSS specification without staging, registering or solving it."""
    if name not in DESIGN:
        raise KeyError("Unknown joint feeder: " + name)
    j = list(DESIGN).index(name)
    family, kv, pu, km, total, trunk, lateral, r, x, r0, x0 = DESIGN[name]
    rng = random.Random(731521 + 43 * j)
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
    """192 locked condition keys; this function never creates labels."""
    for name in DESIGN:
        buses = specs(name)["recommended_der_buses"]
        for bus, scale, kw in product(buses, (.49, .81), (95, 150)):
            yield name, bus, scale, kw
