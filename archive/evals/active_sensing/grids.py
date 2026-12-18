"""Parameterized fresh_risk radial feeders; topology generation only, no solving."""
from __future__ import annotations

from itertools import product
import math
import random
import re

from evals.phase_jepa.data import ROOT
from evals.constraint_regions.dataset import geometry as old_geometry

OUT = ROOT / "outputs" / "research-20261217-risk"

# family, kV, source pu, target path km, total load kW, trunk/lateral A,
# positive/zero-sequence r,x in ohm/km. All values are frozen design parameters.
DESIGN = {
    "risk_amp_1": ("amp", 4.16, 1.013, 1.34, 905, 192, 126, .162, .215, .37, .77),
    "risk_amp_2": ("amp", 4.16, 1.019, 1.57, 1015, 211, 139, .148, .247, .41, .84),
    "risk_amp_3": ("amp", 10.0, 1.015, 24.0, 575, 205, 164, .078, .455, .22, .81),
    "risk_amp_4": ("amp", 10.0, 1.023, 29.0, 490, 236, 176, .071, .505, .19, .86),
    "risk_seq_1": ("seq", 10.0, 1.020, 22.5, 545, 218, 169, .088, .462, .23, .87),
    "risk_seq_2": ("seq", 10.0, 1.026, 27.5, 425, 244, 183, .076, .515, .17, .79),
    "risk_seq_3": ("seq", 4.16, 1.029, 1.48, 835, 264, 181, .105, .232, .33, 1.18),
    "risk_seq_4": ("seq", 4.16, 1.034, 1.68, 780, 278, 196, .096, .257, .29, 1.23),
    "risk_mix_1": ("mix", 10.0, 1.016, 25.5, 590, 91, 63, .087, .485, .24, .91),
    "risk_mix_2": ("mix", 10.0, 1.021, 30.0, 465, 84, 58, .098, .525, .21, .95),
    "risk_mix_3": ("mix", 4.16, 1.012, 1.41, 1120, 229, 157, .173, .286, .46, .86),
    "risk_mix_4": ("mix", 4.16, 1.037, 1.73, 825, 273, 202, .094, .241, .32, 1.29),
}


def signature(edges):
    """Rooted branching signature, invariant to bus names, order and line lengths."""
    children = {}
    for parent, child in edges:
        children.setdefault(parent, []).append(child)

    def visit(node):
        return tuple(sorted(visit(n) for n in children.get(node, [])))

    return visit(0)


def make_tree(j, prior=False):
    """Return 52+j edges and four distinct terminal DER buses for DESIGN index j."""
    if not 0 <= j < len(DESIGN):
        raise IndexError("Unknown fresh_risk topology index")
    rng = random.Random((91307 if prior else 537121) + 37 * j)
    edge_count = (40 if prior else 52) + j
    paths = (6 if prior else 8) + j % 4
    lengths = [2] * paths
    for _ in range(edge_count - 2 * paths):
        lengths[rng.randrange(paths)] += 1
    edges = []
    tips = []
    for k, length in enumerate(lengths):
        candidates = [i for i in range(1, len(edges) + 1) if i not in tips]
        node = 0 if k == 0 else rng.choice(candidates)
        for _ in range(length):
            child = len(edges) + 1
            edges.append((node, child))
            node = child
        tips.append(node)
    if len(edges) != edge_count or len(set(tips)) < 4:
        raise RuntimeError("Invalid fresh_risk tree")
    return edges, tuple(sorted(rng.sample(tips, 4)))


def specs(name):
    """Build an OpenDSS specification without staging, registering or solving it."""
    if name not in DESIGN:
        raise KeyError("Unknown fresh_risk feeder: " + name)
    j = list(DESIGN).index(name)
    family, kv, pu, km, total, trunk, lateral, r, x, r0, x0 = DESIGN[name]
    rng = random.Random(127863 + 43 * j)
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
        for bus, scale, kw in product(buses, (.47, .83), (90, 155)):
            yield name, bus, scale, kw


def _retrospective_shapes():
    """Reconstruct fork10/tree416 line topology without invoking OpenDSS."""
    from evals.phase_jepa.blind import TEST, circuit

    result = {}
    pattern = re.compile(r"^\s*New\s+Line\.f(\d+)\s+bus1=n(\d+)\s+bus2=n(\d+)\b", re.I)
    for name in TEST:
        content, _, _ = circuit(name)
        edges = []
        for line in content.splitlines():
            match = pattern.match(line)
            if match:
                _, parent, child = (int(x) for x in match.groups())
                edges.append((parent, child))
        if not edges:
            raise RuntimeError("Cannot reconstruct retrospective topology: " + name)
        result["retrospective:" + name] = signature(edges)
    return result


def _node_count(shape):
    return 1 + sum(_node_count(child) for child in shape)


def validate_shapes():
    """Require 12 unique radial shapes disjoint from every reconstructable old panel."""
    shapes = {name: signature(make_tree(j)[0]) for j, name in enumerate(DESIGN)}
    if len(set(shapes.values())) != len(DESIGN):
        raise RuntimeError("Repeated fresh_risk topology")
    if sorted(_node_count(shape) for shape in shapes.values()) != list(range(53, 65)):
        raise RuntimeError("Unexpected fresh_risk bus counts")

    old = dict(old_geometry())  # original synthetic dev/cal/test: 16 feeders
    from evals.graph_regions.grids import validate_shapes as old_fresh_shapes

    old.update({"graph:" + k: v for k, v in old_fresh_shapes().items()})
    old.update(_retrospective_shapes())
    old.update({f"active:{j}":signature(make_tree(j, prior=True)[0]) for j in range(12)})
    overlap = set(shapes.values()) & set(old.values())
    if overlap:
        raise RuntimeError("fresh_risk topology overlaps an earlier train/test panel")

    for j, name in enumerate(DESIGN):
        edges, buses = make_tree(j)
        children = {}
        for parent, child in edges:
            children.setdefault(parent, []).append(child)
        if len(buses) != 4 or len(set(buses)) != 4 or any(b in children for b in buses):
            raise RuntimeError("DER buses must be four distinct terminal nodes: " + name)
    return shapes


__all__ = ("OUT", "DESIGN", "specs", "make_tree", "signature", "jobs", "validate_shapes")
