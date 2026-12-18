"""Audited panels, disjoint feeders and independently checked constraint intersections."""
from __future__ import annotations

import numpy as np

from evals.phase_jepa.data import (FEEDERS, blocks, encode, key, read, standard, digest,
                                   PHASES, ACCEPT, POWERS, SOURCE, OUT as PREVIOUS)
from .circuits import OUT, CONFIG, jobs, specs
from .network import satisfies, CONSTRAINTS

PARTS = {"original":set(FEEDERS),"retrospective":{"fork10","tree416"},
         **{k:set(v) for k,v in CONFIG.items()}}


def raw(split):
    if split in ("original","retrospective"):
        if split=="original":
            files = read(PREVIOUS/"checkpoints"/"manifest.json")["panel"]
            if any(digest(SOURCE/"raw"/n)!=v for n,v in files.items()):
                raise ValueError("Original data no longer match previous frozen panel")
        yield from blocks(blind=split=="retrospective")
        return
    folder = OUT/split
    names = read(folder/"manifest.json")
    expected = set(jobs(split))
    if len(names) != len(expected):
        raise ValueError("Wrong panel size")
    for f in PARTS[split]:
        if (folder/(f+".dss")).read_text(encoding="utf-8")!=specs(split,f)["master_dss_content"]:
            raise ValueError("Circuit drift")
    for name,v in names.items():
        if digest(folder/name)!=v:
            raise ValueError("Raw solver file changed")
        block = read(folder/name)
        expected.remove(key(block))
        yield block
    if expected:
        raise ValueError("Missing cases")


def load(split):
    data,exclusions = [],[]
    for b in raw(split):
        if b["feeder"] not in PARTS[split]:
            raise ValueError("Split overlap")
        grades = [b["states"][s]["before"]["grade"] for s in PHASES]
        if "UNKNOWN" in grades:
            raise ValueError(("Unknown initial state",key(b)))
        if not set(grades)<=ACCEPT:
            exclusions.append(dict(key=key(b),before=grades))
            continue
        if split in CONFIG:
            std = standard(b["profile"])
            for state in b["states"].values():
                points = [state["before"]]+[x for step in state["after"].values() for x in step.values()]
                if any(o["grade"]=="UNKNOWN" or o["sub_pct"]>=std.thermal_red_pct or
                       o["reverse_pct"]>=std.reverse_red_min_pct for o in points):
                    raise ValueError(("Incomplete or extra constraint",key(b)))
        p = encode(b)
        if not np.array_equal(satisfies(p.future).all(-1),p.allowed):
            raise ValueError(("Four constraints fail to explain the grade",key(b)))
        if not all(np.isfinite(a).all() for a in (p.inp.x,p.inp.current,p.future)):
            raise ValueError("Nonfinite sample")
        data.append(p)
    observed = {p.inp.ident[0] for p in data} | {x["key"][0] for x in exclusions}
    if not data or observed!=PARTS[split]:
        raise ValueError("No eligible panel or missing feeder records")
    if len({p.inp.ident for p in data})!=len(data):
        raise ValueError("Duplicated condition")
    return data,exclusions


def geometry():
    # Compare the rooted branching pattern, independent of bus labels and segment lengths.
    def tree(lines):
        children = {}
        for line in lines.splitlines():
            if line.startswith("New Line."):
                bus = [x.split("=")[1] for x in line.split() if x.startswith(("bus1=","bus2="))]
                children.setdefault(bus[0],[]).append(bus[1])
        def rec(node):
            return tuple(sorted(rec(c) for c in children.get(node,[])))
        return rec("n0")
    return {name:tree(specs(split,name)["master_dss_content"])
            for split in CONFIG for name in CONFIG[split]}


def support(data):
    summary = {}
    for f in sorted(set(p.inp.ident[0] for p in data)|{"overall"}):
        items = [p for p in data if f=="overall" or p.inp.ident[0]==f]
        flags = np.concatenate([satisfies(p.future) for p in items]).reshape(-1,4)
        summary[f] = dict(groups=len(items), rows=len(flags),fail=int((~flags.all(axis=1)).sum()),
                          violations=dict(zip(CONSTRAINTS,(~flags).sum(axis=0).tolist())),
                          exclusive=dict(zip(CONSTRAINTS,((~flags)&(flags.sum(axis=1,keepdims=True)==3)).sum(axis=0).tolist())))
    return summary
