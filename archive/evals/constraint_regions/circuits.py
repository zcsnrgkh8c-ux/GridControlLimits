"""Fixed synthetic train, calibration and untouched test topologies for OpenDSS."""
from __future__ import annotations

import itertools
import math
import random
from pathlib import Path

from evals.phase_jepa.data import ROOT, POWERS
OUT = ROOT/"outputs"/"research-20261217-constraints"
# family, topology seed, impedance-length factor, supply p.u., ampacity, kV
CONFIG = {
    "dev": {
        "d_drop": ("drop", 51,1.00,1.016,240,10.0),
        "d_high": ("high", 64,1.00,1.042,310,4.16),
        "d_heat": ("heat", 77,1.00,1.018,178,4.16),
        "d_asym": ("asym", 82,1.00,1.022,210,10.0),
    },
    "cal": {
        "c_drop": ("drop", 99, .95,1.021,240,10.0),
        "c_high": ("high", 105, .96,1.043,280,4.16),
        "c_heat": ("heat",119,1.12,1.012,186,4.16),
        "c_asym": ("asym",128,1.07,1.019,200,10.0),
    },
    "test": {
        "t_drop1": ("drop", 142,1.08,1.023,246,10.0),
        "t_drop2": ("drop", 157,.90,1.008,188,10.0),
        "t_high1": ("high", 163,1.10,1.041,303,4.16),
        "t_high2": ("high", 178,.88,1.044,283,4.16),
        "t_heat1": ("heat", 185,1.17,1.025,196,4.16),
        "t_heat2": ("heat", 192,.89,1.009,165,4.16),
        "t_asym1": ("asym", 215,1.09,1.015,225,10.0),
        "t_asym2": ("asym", 228,.92,1.024,210,10.0),
    },
}

# Positive and zero sequence impedances (ohm/km), path scale (km), background kW.
PARAMS = {
    "drop": (.44,.32,.72,1.03,9.2,1370),
    "high": (.10,.26,.30,1.25,1.65,765),
    "heat": (.18,.24,.39,.80,1.10,922),
    "asym": (.082,.480,.240,.83,26.,465),
}


def specs(split,name):
    family,seed,factor,pu,amps,kv = CONFIG[split][name]
    rng = random.Random(seed)
    r,x,r0,x0,length,total = PARAMS[family]
    # Each tree has four terminal load buses and an uneven secondary split.
    main = 3 + seed % 4
    spine = [0] + list(range(1,main+1))
    paths = [spine]
    n = main
    for i in range(3):
        start = rng.randint(1,main-1) if i<2 else rng.choice(paths[1][:-1])
        size = 1+rng.randint(1,3)
        paths.append([start,*range(n+1,n+size+1)])
        n += size
    distances = {0:0.}
    edges = []
    for j,path in enumerate(paths):
        dest = (1.05 if j==0 else (.83,1.15,.92)[j-1])*length*factor
        distance = max(.27*length*factor, dest-distances[path[0]])/(len(path)-1)
        for u,v in zip(path,path[1:]):
            km = distance*rng.uniform(.90,1.10)
            edges.append((u,v,km))
            distances[v] = distances[u]+km
    hz = 50 if kv==10 else 60
    parts = ["Clear",f"Set DefaultBaseFrequency={hz}",
             f"New Circuit.{name} basekv={kv} pu={pu} bus1=n0 mvasc3=350 mvasc1=280",
             f"New LineCode.r nphases=3 units=km r1={r} x1={x} r0={r0} x0={x0} c1=9 c0=4 normamps={amps}"]
    sizes = [rng.uniform(.42,1.55) for _ in edges]
    for (u,v,km),load in zip(edges,sizes):
        parts.append(f"New Line.l{v} phases=3 bus1=n{u} bus2=n{v} linecode=r length={km:.7f} units=km")
        kw = load*total/sum(sizes)
        share = rng.uniform(.08,.33) if family!="asym" else rng.uniform(.05,.23)
        parts.append(f"New Load.b{v} bus1=n{v} phases=3 model=1 kv={kv} kw={kw*(1-share):.5f} pf=0.957")
        node = rng.choice((1,2,3))
        parts.append(f"New Load.s{v} bus1=n{v}.{node} phases=1 model=1 kv={kv/math.sqrt(3):.7f} kw={kw*share:.5f} pf=0.963")
    parts.extend(("New EnergyMeter.head element=Line.l1 terminal=1",f"Set VoltageBases=[{kv}]","CalcVoltageBases","Solve"))
    return dict(feeder_id=name, master_dss_content="\n".join(parts)+"\n",
                nominal_kv=kv, frequency_hz=hz, substation_rated_kva=5000,
                default_standard="cn_dlt2041_2025" if hz==50 else "us_ansi_c84_1",
                recommended_der_buses=tuple("n"+str(p[-1]) for p in paths))


def jobs(split):
    for name in CONFIG[split]:
        buses = specs(split,name)["recommended_der_buses"]
        for bus,scale,kw in itertools.product(buses,(.52,.88),(85,160)):
            yield name,bus,scale,kw
