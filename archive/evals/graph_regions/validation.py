"""Evaluation-side exclusion of incomplete post-action labels.

The frozen generator and feature code remain unchanged. A condition with any
UNKNOWN counterfactual is excluded as a whole, never converted to a pass/fail
label. Its already-built pre-action features are removed by the same row mask.
"""
from __future__ import annotations

import numpy as np

from evals.constraint_regions.network import satisfies
from evals.phase_jepa.data import ACCEPT, PHASES, digest, encode, inputs, key, read
from .grids import DESIGN, OUT
from .simulate import raw


def unverified_actions(block) -> int:
    """Count post-action points without a verified RED/YELLOW/GREEN label."""
    return sum(
        point.get("grade") not in {"GREEN", "YELLOW", "RED"}
        for state in block["states"].values()
        for row in state.get("after", {}).values()
        for point in row.values()
    )


def input_jobs_verified():
    """Jobs represented by both complete labels and the frozen feature cache."""
    for block in raw():
        before = [block["states"][phase]["before"] for phase in PHASES]
        if all(point["grade"] in ACCEPT for point in before) and not unverified_actions(block):
            yield "fresh", key(block), before


def verified_fresh():
    """Load complete panels and their aligned graph features, with exclusions."""
    folder = OUT / "inputs"
    meta = read(folder / "fresh.json")
    path = folder / "fresh.npz"
    if digest(path) != meta["checksum"]:
        raise ValueError("Input cache drift")
    with np.load(path, allow_pickle=False) as data:
        linear, graph = data["linear"], data["graph"]

    prepared = []
    excluded = []
    for block in raw():
        before = [block["states"][phase]["before"] for phase in PHASES]
        grades = [point["grade"] for point in before]
        if "UNKNOWN" in grades:
            raise ValueError(("Initial unknown", key(block)))
        if not set(grades) <= ACCEPT:
            excluded.append(dict(key=key(block), before=grades))
            continue
        missing = unverified_actions(block)
        if missing:
            # inputs() uses only pre-action values and supplies the cache row count.
            panel = inputs(key(block), before, block["profile"])
            prepared.append((panel, None))
            excluded.append(dict(key=key(block), before=grades, unverified=missing))
            continue
        panel = encode(block)
        if not np.array_equal(satisfies(panel.future).all(-1), panel.allowed):
            raise ValueError(("Unrepresented bottleneck", key(block)))
        prepared.append((panel.inp, panel))

    if [item[0].ident for item in prepared] != [tuple(row["key"]) for row in meta["blocks"]]:
        raise ValueError("Counterfactual panel and graph order do not match")

    panels, lin_parts, graph_parts = [], [], []
    offset = 0
    for inp, panel in prepared:
        end = offset + len(inp.cells)
        if panel is not None:
            panels.append(panel)
            lin_parts.append(linear[offset:end])
            graph_parts.append(graph[offset:end])
        offset = end
    if offset != len(linear):
        raise ValueError("Wrong number of cached actions")
    if not panels or not {p.inp.ident[0] for p in panels} | {x["key"][0] for x in excluded} == set(DESIGN):
        raise ValueError("No eligible panel or missing feeder records")

    lin = np.concatenate(lin_parts)
    graph_data = np.concatenate(graph_parts)
    if lin.shape != np.concatenate([p.future for p in panels]).shape or graph_data.shape[:3] != lin.shape[:3]:
        raise ValueError("Wrong number of verified actions")
    return panels, lin, graph_data, excluded
