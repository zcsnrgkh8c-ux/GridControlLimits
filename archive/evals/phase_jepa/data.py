"""Construct input packets independently of every post-action quantity."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from voltpilot.standards import load_standard_profile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs" / "research-20261216" / "phase1"
OUT = ROOT / "outputs" / "research-20261217"
FEEDERS = ("cn_10kv_demo", "ieee13", "ieee34", "ieee123")
PHASES = "ABC"
POWERS = tuple(range(5,301,5))
ACCEPT = {"GREEN","YELLOW"}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def blocks(blind=False):
    if blind:
        folder = OUT / "blind"
        checks = read(folder/"manifest.json")
        if len(checks) != 32:
            raise ValueError("Incomplete new-feeder panel")
    else:
        folder = SOURCE / "raw"
        hashes = read(folder/"manifest.json")["signature"]["hashes"]
        for name, expected in hashes.items():
            if digest(ROOT / name) != expected:
                raise RuntimeError("Original simulation inputs changed: " + name)
        checks = {x.name:digest(x) for x in sorted(folder.glob("*.json")) if x.name!="manifest.json"}
        if len(checks) != 192:
            raise ValueError("Expected 192 original blocks")
    for filename, expected in checks.items():
        path = folder / filename
        if digest(path)!=expected:
            raise RuntimeError("Changed data block " + filename)
        b = read(path)
        if (b["feeder"] in FEEDERS) == blind:
            raise ValueError("Training/test feeder overlap")
        yield b


def key(b):
    return b["feeder"], b["bus"], float(b["scale"]), int(b["existing_kw"])


def cells_for(before):
    """Same noise-free one-bit, equal-prior voltage MSE rule as the phase1 study."""
    head = [tuple(round(o[k]/d) for k,d in zip(("p","q","head_v"),(5,5,.001))) for o in before]
    va = np.array([o["vabc"][0] for o in before])
    values = sorted(set(va))
    partitions = []
    for cut in [None] + [(a+b)/2 for a,b in zip(values,values[1:])]:
        bins = defaultdict(list)
        for i in range(3):
            bins[head[i],cut is not None and va[i]>=cut].append(i)
        cells = tuple(sorted(tuple(v) for v in bins.values()))
        loss = sum(len(c)*np.var(va[list(c)]) for c in cells)
        partitions.append((loss,cells))
    return min(partitions,key=lambda x:x[0])[1]


@lru_cache(maxsize=None)
def standard(profile):
    return load_standard_profile(profile)


def margins(o, std):
    # Positive denotes remaining headroom. Scale by physical units, not panel statistics.
    return np.array([(o["vmin"] - std.v_min_pu)/.02, (std.v_max_pu - o["vmax"])/.02,
                     (std.thermal_red_pct - o["line_pct"])/30,
                     (std.unbalance_short_max_pct - o["unbalance_pct"])/2])


@dataclass
class Inputs:
    ident: tuple
    cells: tuple
    x: np.ndarray      # packet x power x candidate x context features
    current: np.ndarray
    voltage: np.ndarray
    ridge: np.ndarray


@dataclass
class Panel:
    inp: Inputs
    future: np.ndarray
    allowed: np.ndarray


def inputs(ident, before, profile, powers=POWERS):
    """All features come from three *prior* simulations and known requested powers."""
    _, _, scale, kw = ident
    std = standard(profile)
    cells = cells_for(before)
    v = np.array([o["vabc"] for o in before])
    rel = v - v.mean(axis=1,keepdims=True)
    headroom = np.stack([margins(o,std) for o in before])
    # Differences across prior hypotheses estimate a phase effect up to a common offset.
    dv = (v - v.mean(axis=0)) / .02
    dm = headroom - headroom.mean(axis=0)
    power = np.asarray(powers,dtype=float)[:,None]
    ratio = power/kw
    p = power/300
    xx, currents, voltage, ridge = [], [], [], []
    for c in cells:
        idx = list(c)
        low = headroom[idx].min(axis=0)
        u, d = v[idx], rel[idx]
        voltage.append(np.broadcast_to(u.min(axis=0),(len(power),3)))
        currents.append(np.broadcast_to(np.arcsinh(low), (len(power),3,4)))
        act, legacy = [], []
        for a in range(3):
            order = [a, (a+1)%3, (a-1)%3]
            f = np.array([len(c),scale,kw,float(a in c),*low,
                          u[:,a].min(),u[:,a].mean(),u[:,a].max(),
                          d[:,a].min(),d[:,a].mean(),d[:,a].max(),
                          d[:,order[1]].min(),d[:,order[2]].min()])
            legacy.append(np.column_stack((np.tile(f,(len(p),1)),p,p*f)))
            local = np.concatenate([(u[:,order].min(axis=0)-1)/.02,
                                    (u[:,order].max(axis=0)-1)/.02,
                                    d[:,order].mean(axis=0)/.02,
                                    dv[a,order], dm[a], [float(a in c),len(c),scale,kw/150]])
            # Pre-state contrasts only. Never use an observed post-action value here.
            scaled = ratio * dv[a,order]
            approx = (u[:,order]-1)/.02 + scaled[:,None,:]
            act.append(np.column_stack((np.tile(local,(len(p),1)),p,ratio,scaled,ratio*dm[a],
                       approx.min(axis=(1,2)),approx.max(axis=(1,2)))))
        xx.append(np.stack(act,axis=1))
        ridge.append(np.stack(legacy,axis=1))
    return Inputs(ident,cells,np.stack(xx),np.stack(currents),np.stack(voltage),np.stack(ridge))


def encode(block):
    before = [block["states"][s]["before"] for s in PHASES]
    if any(o["grade"] not in ACCEPT for o in before):
        return None
    inp = inputs(key(block),before,block["profile"])
    std = standard(block["profile"])
    items = [block["states"][s]["after"][str(p)][a] for s in PHASES for p in POWERS for a in PHASES]
    if any(o["grade"] not in {"GREEN","YELLOW","RED"} for o in items):
        raise ValueError("No labels for unverified actions: " + str(inp.ident))
    y = np.array([o["grade"] in ACCEPT for o in items]).reshape(3,-1,3)
    future = np.stack([margins(o,std) for o in items]).reshape(3,-1,3,4)
    return Panel(inp,np.stack([np.arcsinh(future[list(c)].min(axis=0)) for c in inp.cells]),
                 np.stack([y[list(c)].all(axis=0) for c in inp.cells]))


def panel(blind=False):
    result, excluded = [], []
    for block in blocks(blind):
        item = encode(block)
        if item is None:
            excluded.append(key(block))
        else:
            result.append(item)
    if len({p.inp.ident for p in result}) != len(result):
        raise ValueError("Duplicate blocks")
    return result,excluded
