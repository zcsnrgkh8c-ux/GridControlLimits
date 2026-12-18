"""New test-only radial trees, with varying lengths, impedance and branch ampacity."""
from __future__ import annotations
from itertools import product
from pathlib import Path
import random
import math
from evals.phase_jepa.data import ROOT
from evals.constraint_regions.dataset import geometry as old_geometry

OUT = ROOT/"outputs"/"research-20261217-graph"
# kV, source pu, target path km, total load, thermal trunk (A), thermal branches (A),
# and positive/zero sequence r,x in ohm/km. Synthetic stress tests only.
DESIGN = {
    "amp_1":(4.16,1.017,1.22,978,200,143,.17,.23,.35,.72),
    "amp_2":(4.16,1.021,1.46,954,224,131,.15,.26,.40,.81),
    "amp_3":(4.16,1.011,1.10,825,180,122,.20,.19,.42,.70),
    "amp_4":(4.16,1.024,1.72,1092,221,154,.14,.24,.38,.75),
    "seq_1":(10.,1.024,25.,530,220,180,.084,.47,.24,.85),
    "seq_2":(10.,1.018,28.,447,200,190,.065,.52,.20,.82),
    "seq_3":(10.,1.022,23.,625,250,205,.103,.53,.23,.89),
    "seq_4":(10.,1.027,31.,380,270,190,.081,.43,.18,.76),
    "coupled_1":(10.,1.019,27.,509,79,56,.092,.48,.25,.93),
    "coupled_2":(10.,1.017,26.,610,74,61,.115,.52,.26,.88),
    "low":(10.,1.016,10.4,1380,250,195,.455,.34,.75,1.04),
    "high":(4.16,1.038,1.59,806,290,210,.091,.25,.31,1.27),
}


def signature(edges):
    children = {}
    for parent,child in edges:
        children.setdefault(parent,[]).append(child)
    def visit(node):
        return tuple(sorted(visit(n) for n in children.get(node,[])))
    return visit(0)


def make_tree(j):
    # Distinct bus counts (17..28). At each split, add one new spur and preserve existing tips.
    rng=random.Random(34100+19*j)
    count=16+j
    paths=5+j%3
    lengths=[2]*paths
    for _ in range(count-2*paths):
        lengths[rng.randrange(paths)]+=1
    edges=[]
    tip=[]
    for k,length in enumerate(lengths):
        node=0 if k==0 else rng.choice([i for i in range(1,len(edges)+1) if i not in tip])
        for _ in range(length):
            child=len(edges)+1
            edges.append((node,child))
            node=child
        tip.append(node)
    return edges,tuple(sorted(rng.sample(tip,4)))


def specs(name):
    j = list(DESIGN).index(name)
    rng = random.Random(617410 + 13*j)
    kv,pu,km,total,trunk,lateral,r,x,r0,x0 = DESIGN[name]
    edges,buses=make_tree(j)
    depths={0:0}
    for u,v in edges:
        depths[v]=depths[u]+1
    target=sum(depths[t] for t in buses)/4
    sizes=[rng.uniform(.25,1.7) for _ in edges]
    freq = 60 if kv<5 else 50
    rows = ["Clear",f"Set DefaultBaseFrequency={freq}",
            f"New Circuit.{name} basekv={kv} pu={pu} bus1=g0 mvasc3=320 mvasc1=270"]
    for i,(u,v) in enumerate(edges):
        factor=rng.uniform(.81,1.20)
        length=km/target*rng.uniform(.75,1.23)
        amp = trunk if u==0 else (max(trunk*.85,lateral) if depths[u]==1 else lateral)*rng.uniform(.90,1.14)
        rows += [f"New Line.edge{v} phases=3 bus1=g{u} bus2=g{v} length={length:.7f} units=km "
                 f"r1={r*factor:.7f} x1={x*factor:.7f} r0={r0*factor:.7f} x0={x0*factor:.7f} "
                 f"c1=9 c0=4 normamps={amp:.5f}"]
        single=rng.randrange(1,4)
        frac=rng.uniform(.07,.32)
        power=total*sizes[i]/sum(sizes)
        rows += [f"New Load.three{v} bus1=g{v} phases=3 conn=wye kv={kv} kw={power*(1-frac):.5f} pf=.955",
                 f"New Load.one{v} bus1=g{v}.{single} phases=1 conn=wye kv={kv/math.sqrt(3):.7f} kw={power*frac:.5f} pf=.968"]
    rows.extend(("New EnergyMeter.head element=Line.edge1 terminal=1",f"Set VoltageBases=[{kv}]","CalcVoltageBases","Solve"))
    return dict(feeder_id=name,master_dss_content="\n".join(rows)+"\n",
                nominal_kv=kv,frequency_hz=freq,substation_rated_kva=5000,
                default_standard="cn_dlt2041_2025" if freq==50 else "us_ansi_c84_1",
                recommended_der_buses=tuple(f"g{i}" for i in buses))


def jobs():
    for name in DESIGN:
        for bus,scale,kw in product(specs(name)["recommended_der_buses"],(.48,.82),(92,155)):
            yield name,bus,scale,kw


def validate_shapes():
    shapes={f:signature(make_tree(j)[0]) for j,f in enumerate(DESIGN)}
    if len(set(shapes.values()))!=len(DESIGN) or set(shapes.values()) & set(old_geometry().values()):
        raise RuntimeError("Repeated generation topology")
    return shapes
