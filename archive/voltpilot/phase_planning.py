"""Finite, three-state phase selection under bounded measurement error.

This module only reasons over counterfactual results. It never controls equipment.
One request has a known load, location and profile. Only the existing phase varies.
"""

from __future__ import annotations

from decimal import Decimal
from itertools import combinations, product
from typing import Annotated, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

Phase = Literal["A", "B", "C"]
PHASES: tuple[Phase, ...] = ("A", "B", "C")
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)]
Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False, strict=True)]


class ObservationBudget(BaseModel):
    """One remote voltage comparison; the error is an inclusive absolute bound."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    sensors: tuple[Phase, ...] = PHASES
    error_pu: Nonnegative = 0.005
    head_steps: tuple[Positive, Positive, Positive] = (5.0, 5.0, 0.001)


class PhaseState(BaseModel):
    """One baseline hypothesis with complete or explicitly uncertain action labels."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    existing: Phase
    head: tuple[float, float, Positive]  # kW, kvar, mean voltage in p.u.
    vabc: tuple[Positive, Positive, Positive]
    allowed: frozenset[Phase]
    unknown: frozenset[Phase] = frozenset()

    @model_validator(mode="after")
    def disjoint(self) -> PhaseState:
        if self.allowed & self.unknown:
            raise ValueError("An unverified action cannot be marked feasible")
        return self


def _shared(states: Sequence[PhaseState]) -> list[Phase]:
    return [a for a in PHASES if all(a in s.allowed for s in states)]


def _rule(head, states, bit=None):
    return dict(head_bin=list(head), bit=bit, possible_existing=[s.existing for s in states],
                actions=_shared(states))


def _cuts(states, sensors, error):
    """Find every useful threshold interval by enumerating the two decoded actions."""
    for sensor in PHASES:
        if sensor not in sensors:
            continue
        values = [Decimal(str(s.vabc[PHASES.index(sensor)])) for s in states]
        for low, high in product(PHASES, repeat=2):
            if any(not s.allowed.intersection((low, high)) for s in states):
                continue
            # For bit 0 (reading < cut), each low-only state must stay below
            # the cut even at +error. High-only states must stay >= cut at -error.
            left = max(v + error for v, s in zip(values, states) if high not in s.allowed)
            right = min(v - error for v, s in zip(values, states) if low not in s.allowed)
            if left >= right:
                continue
            cut = Decimal(str(float((left + right) / 2)))
            if not left < cut <= right:
                cut = Decimal(str(float(right)))
            if not left < cut <= right:
                continue
            yield min(cut - left, right - cut), sensor, cut, values


def plan_observation(
    states: Sequence[PhaseState], budget: ObservationBudget = ObservationBudget(),
) -> dict:
    """Build a decision table indexed only by quantized head and optional bit.

    The bit counts only the sensor reply. A threshold is fixed offline for this
    request. All allowed actions in a row work for every state producing that row.
    """
    if len(states) != 3 or {s.existing for s in states} != set(PHASES):
        raise ValueError("Provide exactly one state for each existing phase A, B and C")
    states = sorted(states, key=lambda s: s.existing)
    bins = {}
    for s in states:
        index = tuple(round(x / step) for x, step in zip(s.head, budget.head_steps))
        bins.setdefault(index, []).append(s)
    result = dict(status="incomplete", ideal_bits=None, measurement=None, rules=[],
                  budget=budget.model_dump(mode="json"),
                  allowed={s.existing: sorted(s.allowed) for s in states})
    if any(s.unknown for s in states):
        return dict(result, unverified={s.existing: sorted(s.unknown) for s in states if s.unknown})
    blocked = [s.existing for s in states if not s.allowed]
    if blocked:
        return dict(result, status="change_request", blocked_states=blocked)

    direct = [_rule(key, group) for key, group in bins.items() if _shared(group)]
    if len(direct) == len(bins):
        return dict(result, status="direct", ideal_bits=0, rules=direct)

    # Three states leave at most one nontrivial, unresolved head bin.
    head, unresolved = next((key, g) for key, g in bins.items() if not _shared(g))
    one_bit = any(all(s.allowed.intersection(pair) for s in unresolved)
                  for pair in combinations(PHASES, 2))
    result.update(ideal_bits=1 if one_bit else 2,
                  conflict=[s.existing for s in unresolved])
    if not one_bit:
        return dict(result, status="more_bits")
    error = Decimal(str(budget.error_pu))
    best = max(_cuts(unresolved, budget.sensors, error), key=lambda x: x[0], default=None)
    if best is None:
        return dict(result, status="sensor_limit")
    margin, sensor, cut, values = best
    low = [s for s, v in zip(unresolved, values) if v - error < cut]
    high = [s for s, v in zip(unresolved, values) if v + error >= cut]
    rules = direct + [_rule(head, low, 0), _rule(head, high, 1)]
    if any(not r["actions"] or not r["possible_existing"] for r in rules):
        raise RuntimeError("No verified action for a possible observation")
    return dict(result, status="measure_one_bit", rules=rules, measurement={
        "phase": sensor, "threshold_pu": float(cut), "bit_1_if": ">=",
        "remaining_margin_pu": float(margin), "head_bin": list(head),
    })
