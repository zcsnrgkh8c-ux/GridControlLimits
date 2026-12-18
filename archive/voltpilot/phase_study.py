"""Local OpenDSS prototype for fixed-phase EV requests on built-in feeders."""

from __future__ import annotations

from hashlib import sha256
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from voltpilot.engine import (OpenDSSEngine, SimulationError, _get_dss_on_worker,
                              _run_on_dss_thread)
from voltpilot.feeders.registry import get_feeder_spec
from voltpilot.phase_planning import (PHASES, Nonnegative, ObservationBudget,
                                      PhaseState, Positive, plan_observation)
from voltpilot.schemas import DERModification
from voltpilot.standards import load_standard_profile

_HEAD = {"cn_10kv_demo": "b0_sub", "ieee13": "650", "ieee34": "800", "ieee123": "150"}


class PhaseRequest(BaseModel):
    """Sampled commands, including intermediate levels the equipment must visit."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)
    feeder_id: Literal["cn_10kv_demo", "ieee13", "ieee34", "ieee123"]
    bus: str = Field(min_length=1)
    existing_kw: Positive
    profile_kw: tuple[Nonnegative, ...] = Field(min_length=1)
    load_scale: Positive = Field(default=1.0, le=10)
    criterion: Literal["nonred", "green"] = "nonred"
    budget: ObservationBudget = ObservationBudget()


def _load(req, phase, kw, name):
    # The existing engine applies LoadMult to EVs as well as background loads.
    scale = req.load_scale if abs(req.load_scale - 1.0) > 1e-6 else 1.0
    nominal = kw / scale
    if not math.isfinite(nominal):
        raise ValueError("Non-finite scaled load")
    return DERModification(bus=req.bus, der_type="ev", phases=1, name=name,
                           node_phase=PHASES.index(phase) + 1, kw=nominal)


def _power(ckt, name, target):
    ckt.SetActiveElement("Load." + name)
    if ckt.ActiveCktElement.Name.lower() != "load." + name:
        return None
    value = float(sum(ckt.ActiveCktElement.Powers[::2]))
    if not math.isfinite(value) or value <= 0 or abs(value-target) > max(0.1, 0.005*target):
        return None
    return value


def _point(engine, ckt, spec, std, existing, added):
    sol = ckt.Solution
    if not sol.Converged or sol.ControlIterations >= sol.MaxControlIterations:
        return dict(grade="UNKNOWN", reason="unverified_convergence")
    actual = _power(ckt, "vp_existing", existing)
    actual_new = _power(ckt, "vp_added", added) if added else 0.0
    if actual is None or actual_new is None:
        return dict(grade="UNKNOWN", reason="unverified_power")
    buses = engine._extract_bus_voltages(ckt)
    met = engine._extract_metrics(ckt, spec, buses, True)
    values = (met.v_min_pu, met.v_max_pu, met.max_line_loading_pct, met.max_unbalance_pct)
    if not met.converged or not buses or any(x is None or not math.isfinite(x) for x in values):
        return dict(grade="UNKNOWN", reason="unverified_metrics")
    screened = [b for b in buses if b.bus.lower() not in ("sourcebus", "src_110")] or buses
    report = std.evaluate(met, screened)
    return dict(grade=report.grade, reason=report.dominant_bottleneck,
                existing_kw=actual, delivered_kw=actual_new, vmin_pu=met.v_min_pu,
                vmax_pu=met.v_max_pu, line_pct=met.max_line_loading_pct,
                unbalance_pct=met.max_unbalance_pct, taps=met.regulator_taps,
                violations=[v.model_dump(mode="json") for v in report.violations if v.severity=="RED"])


def _study(req: PhaseRequest) -> dict:
    engine = OpenDSSEngine()
    spec = get_feeder_spec(req.feeder_id)
    std = load_standard_profile(spec.default_standard)
    accepted = {"GREEN", "YELLOW"} if req.criterion == "nonred" else {"GREEN"}
    answer = dict(
        scope="finite_scenario_simulation", request=req.model_dump(mode="json"),
        standard=std.id, head_bus=_HEAD[req.feeder_id],
        master_sha256=sha256(spec.master_dss.read_bytes()).hexdigest(),
        standard_settings=std.raw, initial={}, trajectories={},
    )

    def start(phase):
        load = _load(req, phase, req.existing_kw, "vp_existing")
        snap = engine.run_power_flow(spec.id, std, req.load_scale, [load], save_snapshot=False)
        eng = _get_dss_on_worker().DSS
        ckt = eng.ActiveCircuit
        point = _point(engine, ckt, spec, std, req.existing_kw, 0)
        if point["grade"] == "UNKNOWN" or not snap.converged:
            return eng, ckt, dict(grade="UNKNOWN", reason=point.get("reason") or "initial_solve")
        bus, phases, _ = engine._resolve_bus(ckt, req.bus)
        if not {1, 2, 3}.issubset(phases):
            raise SimulationError(code="PHASE_MISMATCH", message="选相研究需要具备 A、B、C 三相的母线。")
        ckt.SetActiveBus(bus)
        local = ckt.ActiveBus
        v = dict(zip(local.Nodes, local.puVmagAngle[::2]))
        head = next((b for b in snap.bus_voltages if b.bus.lower()==_HEAD[spec.id]), None)
        if head is None:
            return eng, ckt, dict(grade="UNKNOWN", reason="missing_head")
        point.update(head=[snap.metrics.substation_p_kw, snap.metrics.substation_q_kvar, head.v_mean_pu],
                     vabc=[round(float(v[i]), 8) for i in (1, 2, 3)])
        if any(x is None or not math.isfinite(x) for x in point["head"] + point["vabc"]):
            return eng, ckt, dict(grade="UNKNOWN", reason="missing_measurement")
        return eng, ckt, point

    initial = answer["initial"]
    for existing in PHASES:
        initial[existing] = start(existing)[2]
    excluded = [s for s in PHASES if initial[s]["grade"] not in accepted]
    if excluded:
        status = "incomplete" if any(initial[s]["grade"] == "UNKNOWN" for s in excluded) else "baseline_excluded"
        return dict(answer, decision=dict(status=status, excluded=excluded, rules=[]))

    states = []
    for existing in PHASES:
        allowed, unknown = set(), set()
        paths = answer["trajectories"][existing] = {}
        for action in PHASES:
            eng, ckt, point = start(existing)
            if point != initial[existing]:
                return dict(answer, decision=dict(status="incomplete", reason="initial_state_changed", rules=[]))
            points = []
            created = False
            for index, target in enumerate(req.profile_kw, start=1):
                if target:
                    added = _load(req, action, target, "vp_added")
                    if not created:
                        engine._apply_modifications(ckt, eng, [added])
                        created = True
                    else:
                        q = added.kw * math.tan(math.acos(0.98))
                        eng.Text.Command = f"Edit Load.vp_added enabled=yes kw={added.kw:.4f} kvar={q:.4f}"
                elif created:
                    eng.Text.Command = "Edit Load.vp_added enabled=no"
                ckt.Solution.Solve()
                point = _point(engine, ckt, spec, std, req.existing_kw, target)
                points.append(dict(step=index, requested_kw=target, **point))
                if point["grade"] == "UNKNOWN":
                    unknown.add(action)
                    break
            first = next((p["step"] for p in points if p["grade"] not in accepted), None)
            if first is None:
                allowed.add(action)
            paths[action] = dict(first_rejected_step=first, points=points)
        states.append(PhaseState(existing=existing, head=initial[existing]["head"],
                                 vabc=initial[existing]["vabc"], allowed=allowed, unknown=unknown))
    return dict(answer, decision=plan_observation(states, req.budget))


def run_phase_study(request: PhaseRequest) -> dict:
    """Simulate all nine branches on the DSS thread. No ledger writes or real control."""
    return _run_on_dss_thread(lambda: _study(request))
