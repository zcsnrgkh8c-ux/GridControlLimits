"""Decision-table bounds and real OpenDSS path replays for the offline prototype."""
from __future__ import annotations

import itertools
import json
from concurrent.futures import ThreadPoolExecutor

from pydantic import ValidationError
import pytest

from evals.evaluate_phase_planning import check_rules
from voltpilot.engine import SimulationError
from voltpilot.phase_planning import PHASES, ObservationBudget, PhaseState, plan_observation
from voltpilot.phase_study import PhaseRequest, run_phase_study


def scenarios(menus, readings=(0.98, 1.0, 1.02)):
    return [PhaseState(existing=s, head=(100, 10, 1), vabc=(v, 1, 1), allowed=set(menu))
            for s, menu, v in zip(PHASES, menus, readings)]


def request(**values):
    return PhaseRequest(**dict(dict(feeder_id="cn_10kv_demo", bus="b6", existing_kw=150,
                                    profile_kw=[50, 250, 300]), **values))


def test_triple_conflict_middle_state_can_produce_either_bit():
    states = scenarios(["BC", "AC", "AB"])
    plan = plan_observation(states)
    assert plan["status"] == "measure_one_bit"
    assert plan["measurement"]["threshold_pu"] == 1.0
    assert plan["measurement"]["remaining_margin_pu"] == 0.015
    assert [r["possible_existing"] for r in plan["rules"]] == [["A", "B"], ["B", "C"]]
    assert [r["actions"] for r in plan["rules"]] == [["C"], ["A"]]
    assert plan_observation(states[::-1]) == plan
    check_rules(states, plan)


def test_equality_at_error_bound_and_alternative_sensor():
    states = scenarios(["A", "B", "AB"], (0.99, 1.01, 1))
    states[0] = states[0].model_copy(update={"vabc": (0.99, 0.97, 1.0)})
    blocked = plan_observation(states, ObservationBudget(sensors=("A",), error_pu=0.01))
    assert blocked["status"] == "sensor_limit" and blocked["ideal_bits"] == 1
    assert blocked["rules"] == []
    available = plan_observation(states, ObservationBudget(error_pu=0.01))
    assert available["measurement"]["phase"] == "B"
    check_rules(states, available)


def test_head_information_already_separates_some_worlds():
    states = scenarios(["A", "B", "C"])
    assert plan_observation(states)["status"] == "more_bits"
    states[2] = states[2].model_copy(update={"head": (110, 10, 1)})
    result = plan_observation(states)
    assert result["ideal_bits"] == 1
    check_rules(states, result)
    states[0] = states[0].model_copy(update={"head": (90, 10, 1)})
    direct = plan_observation(states, ObservationBudget(sensors=()))
    assert direct["status"] == "direct"
    check_rules(states, direct)


def test_incomplete_is_not_physical_infeasibility():
    states = scenarios(["", "A", "A"])
    assert plan_observation(states)["blocked_states"] == ["A"]
    states[0] = states[0].model_copy(update={"unknown": frozenset("BC")})
    plan = plan_observation(states)
    assert plan["status"] == "incomplete" and not plan["rules"]
    with pytest.raises(ValueError):
        plan_observation(states[:2])
    with pytest.raises(ValueError):
        plan_observation([states[0], states[1], states[1]])
    with pytest.raises(ValidationError):
        PhaseState(existing="A", head=(0, 0, 1), vabc=(1,1,1), allowed={"B"}, unknown={"B"})


def test_all_512_action_tables_on_three_error_intervals():
    # Independent oracle by testing each distinct packet partition, including ties.
    menus = [set(t) for size in range(4) for t in itertools.combinations(PHASES, size)]
    readings = (980, 1000, 1020)
    for error in (0, 10, 20):
        endpoints = sorted({v + sign*error for v in readings for sign in (-1,1)})
        budget = ObservationBudget(sensors=("A",), error_pu=error / 1000)
        for table in itertools.product(menus, repeat=3):
            states = scenarios(table)
            plan = plan_observation(states, budget)
            if not all(table):
                expected = "change_request"
            elif set.intersection(*table):
                expected = "direct"
            elif not any(len(set(x)) <= 2 for x in itertools.product(*table)):
                expected = "more_bits"
            else:
                expected = "sensor_limit"
                for cut in endpoints:
                    low = [t for t, v in zip(table, readings) if v-error < cut]
                    high = [t for t, v in zip(table, readings) if v+error >= cut]
                    if low and high and set.intersection(*low) and set.intersection(*high):
                        expected = "measure_one_bit"
                        break
            assert plan["status"] == expected
            check_rules(states, plan)


@pytest.mark.parametrize("bad", [
    {"existing_kw": float("inf")}, {"profile_kw": [0, float("nan")]}, {"profile_kw": []},
    {"profile_kw": [-1]}, {"load_scale": 0}, {"bus": " "}, {"criterion": "unknown"},
    {"budget": {"error_pu": -0.1}}, {"budget": {"head_steps": [0, 5, 0.001]}},
])
def test_invalid_requests(bad):
    with pytest.raises(ValidationError):
        request(**bad)


def test_open_dss_same_end_different_paths_and_first_failure():
    direct = run_phase_study(request(profile_kw=[100, 200, 300]))
    measured = run_phase_study(request())
    assert direct["decision"]["rules"][0]["actions"] == ["A"]
    assert measured["decision"]["status"] == "measure_one_bit"
    path = measured["trajectories"]["A"]["A"]
    assert path["first_rejected_step"] == 2
    assert path["points"][1]["reason"] == "undervoltage"
    assert path["points"][1]["violations"]
    assert path["points"][-1]["grade"] == "YELLOW"
    assert path["points"][1]["taps"] != path["points"][-1]["taps"]
    assert path["points"][-1]["vmin_pu"] == pytest.approx(
        direct["trajectories"]["A"]["A"]["points"][-1]["vmin_pu"], abs=1e-5)
    json.dumps(measured, allow_nan=False)


def test_off_then_on_load_is_compensated_after_scaling():
    result = run_phase_study(request(load_scale=0.6, profile_kw=[0, 150, 0, 150]))
    for branches in result["trajectories"].values():
        for path in branches.values():
            assert [p["delivered_kw"] for p in path["points"]] == pytest.approx([0, 150, 0, 150], abs=0.1)
            assert all(abs(p["existing_kw"]-150) < 0.1 for p in path["points"])


def test_baseline_failure_and_unverified_power_are_not_actionable(monkeypatch):
    excluded = run_phase_study(request(feeder_id="ieee13", bus="633", existing_kw=75))
    assert excluded["decision"]["status"] == "baseline_excluded"
    assert excluded["trajectories"] == {}
    import voltpilot.phase_study as study
    original = study._power
    monkeypatch.setattr(study, "_power",
                        lambda c, n, t: None if n=="vp_added" else original(c, n, t))
    unknown = run_phase_study(request())
    assert unknown["decision"]["status"] == "incomplete" and not unknown["decision"]["rules"]


def test_multiple_callers_and_wrong_bus():
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_phase_study, [request(), request(bus="b8", existing_kw=75)]))
    assert [r["decision"]["status"] for r in results] == ["measure_one_bit", "more_bits"]
    with pytest.raises(SimulationError) as exc:
        run_phase_study(request(bus="nonexistent"))
    assert exc.value.code == "INVALID_BUS"
