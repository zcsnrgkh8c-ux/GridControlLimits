"""Offline check on previously unscanned commands. Run as python -m evals.evaluate_phase_planning."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from itertools import product
import json

from voltpilot.feeders.registry import BUILTIN_FEEDER_IDS, get_feeder_spec
from voltpilot.phase_planning import PHASES, ObservationBudget, PhaseState, plan_observation
from voltpilot.phase_study import PhaseRequest, run_phase_study

PROFILES = ((65, 145, 225, 285), (90, 210, 135, 285))


def check_rules(states, plan):
    """Test both error endpoints against the physical action labels for each state."""
    if plan["status"] not in ("direct", "measure_one_bit"):
        if plan["rules"]:
            raise AssertionError("Non-actionable result exposed a rule")
        return
    budget = plan["budget"]
    for state in states:
        head = [round(x / step) for x, step in zip(state.head, budget["head_steps"])]
        sensor = plan["measurement"]
        for sign in (-1, 1):
            bit = None
            if sensor and head == sensor["head_bin"]:
                v = state.vabc[PHASES.index(sensor["phase"])]
                measured = Decimal(str(v)) + sign * Decimal(str(budget["error_pu"]))
                bit = int(measured >= Decimal(str(sensor["threshold_pu"])))
            rows = [r for r in plan["rules"] if r["head_bin"] == head and r["bit"] == bit]
            if len(rows) != 1 or not rows[0]["actions"] or not set(rows[0]["actions"]) <= state.allowed:
                raise AssertionError((head, state, bit, plan))


def evaluate(request):
    output = run_phase_study(request)
    decision = output["decision"]
    row = dict(request=request.model_dump(mode="json"), decision=decision)
    if decision["status"] in ("baseline_excluded", "incomplete"):
        return row
    states = []
    for existing in PHASES:
        actual = output["trajectories"][existing]
        before = output["initial"][existing]
        allowed = {a for a in PHASES if len(actual[a]["points"]) == len(request.profile_kw)
                   and all(x["grade"] in ("GREEN", "YELLOW") for x in actual[a]["points"])}
        if sorted(allowed) != decision["allowed"][existing]:
            raise AssertionError("Action set and solver trace disagree")
        states.append(PhaseState(existing=existing, head=before["head"], vabc=before["vabc"], allowed=allowed))
    check_rules(states, decision)
    a_only = plan_observation(states, ObservationBudget(sensors=("A",)))
    check_rules(states, a_only)
    row["a_only"] = a_only["status"]
    return row


def main():
    jobs = [
        PhaseRequest(feeder_id=f, bus=bus, load_scale=scale, existing_kw=165, profile_kw=profile)
        for f in sorted(BUILTIN_FEEDER_IDS)
        for bus, scale, profile in product(get_feeder_spec(f).recommended_der_buses, (0.52, 0.90), PROFILES)
    ]
    with ProcessPoolExecutor(max_workers=4) as workers:
        rows = list(workers.map(evaluate, jobs))
    counts = Counter(row["decision"]["status"] for row in rows)
    extra = sum(row.get("a_only") == "sensor_limit" and row["decision"]["status"] == "measure_one_bit"
                for row in rows)
    print(json.dumps({"counts": counts, "additional_vs_A": extra, "cases": rows}, allow_nan=False))


if __name__ == "__main__":
    main()
