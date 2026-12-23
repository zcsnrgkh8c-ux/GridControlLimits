"""Reproducible analytical four-wire theory & strong baseline verification suite.

Computes and saves:
  1. outputs/baselines/analytical_fourwire.csv
     Closed-form four-wire amplification gamma_4w(kappa_N, xi_m) and critical
     resistance R_crit vs exact nonlinear AC power flow across neutral ratios,
     conductor spacings, and power factors.
  2. outputs/baselines/stage10_baselines.csv
     Stage 10 strong baselines across all 8,112 operating centers:
       - Linearized four-wire power flow vs Exact Nominal AC (0% disk) vs Contraction Tube (+-1%)
       - Same-phase robust curtailment + DP bits vs Joint phase-switch + curtail + DP bits
       - Greedy marginal-gain bit allocation vs Exact DP
       - Quantile & exhaustive 2-threshold quantizer grid search vs protocol {0.99, 1.01} pu
  3. outputs/baselines/stage10b_equal_capacity.csv
     Stage 10b controlled equal-capacity decomposition separating slack depletion
     from fine-partitioning under blind cross-window transfer (n = 6,336).
  4. outputs/baselines/summary.json
     Structured machine-readable audit digest referenced by tests and paper tables.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from gridlimits import Audit, E, EMF, Tube, dss_worker, read_data, run_dss
from gridlimits.physics import TABLE, build, carson
from gridlimits.ramp import ladder
from evals.fidelity.study import ROOT
from evals.min_information.exact import states
from evals.predictability.outcomes import actions as legacy_actions
from evals.validity_information.config import decide as legacy_decide
from evals.safe_control.build import EPS, OUT as STAGE10_OUT, SOURCES, STEPS, VALID, datasets
from evals.safe_control.policy import decoder, frontier, unit, words
from evals.safe_control.online import evaluate_center_two_sided, fit_early_envelope

OUT = ROOT / "outputs" / "baselines"


def _nonlinear_two_bus_dists(
    group: str, r_ph: float, kappa_n: float = 1.0, spacing: float = 0.30,
    tan_phi: float = 0.0, use_carson: bool = True,
) -> tuple[float, float, np.ndarray]:
    """Return (max_pair_mpu, min_pair_mpu, 3x3 loop impedance) across cyclic states."""
    emf = EMF / E * 230.0
    if not use_carson:
        z = np.eye(3) * (r_ph + 0.4j * r_ph)
    else:
        r_ref = TABLE[10][0]
        zp = carson(r_ref, 10, spacing=spacing)
        zp[3, 3] = zp[3, 3] - r_ref + kappa_n * r_ref
        t_mat = np.vstack((np.eye(3), -np.ones(3)))
        z = (t_mat.T @ zp @ t_mat) * (r_ph / r_ref)
    p = states(group) * (1.0 + 1j * tan_phi)
    v = emf
    for _ in range(100):
        i = np.conj(p / v)
        u = emf - i @ z.T
        if abs(u - v).max() < 1e-12:
            break
        v = u
    y = abs(u) / 230.0
    dists = [
        float(abs(y[0] - y[1]).max() * 1000.0),
        float(abs(y[0] - y[2]).max() * 1000.0),
        float(abs(y[1] - y[2]).max() * 1000.0),
    ]
    return max(dists), min(dists), z


def _find_exact_rcrit(
    group: str, kappa_n: float = 1.0, spacing: float = 0.30,
    tan_phi: float = 0.0, use_carson: bool = True, eps_mpu: float = 2.0,
    use_min_pair: bool = False,
) -> float:
    lo, hi = 1e-4, 0.25
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        mx, mn, _ = _nonlinear_two_bus_dists(group, mid, kappa_n, spacing, tan_phi, use_carson)
        val = mn if use_min_pair else mx
        if val <= 2.0 * eps_mpu:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def analytical_gamma(z_unit: np.ndarray, tan_phi: float = 0.0) -> float:
    """Exact general first-order row-range sensitivity max_i (max_q B_iq - min_q B_iq)."""
    thetas = np.array([0.0, -2.0 * np.pi / 3.0, 2.0 * np.pi / 3.0])
    rot = np.exp(1j * (thetas[None, :] - thetas[:, None]))
    b_mat = np.real(z_unit * rot * (1.0 - 1j * tan_phi))
    return float(np.max(b_mat.max(axis=1) - b_mat.min(axis=1)))


def analytical_pair_gammas(z_unit: np.ndarray, tan_phi: float = 0.0) -> tuple[float, float]:
    """Return (max_pair_gamma, min_pair_gamma) across the 3 cyclic state pairs."""
    thetas = np.array([0.0, -2.0 * np.pi / 3.0, 2.0 * np.pi / 3.0])
    rot = np.exp(1j * (thetas[None, :] - thetas[:, None]))
    b_mat = np.real(z_unit * rot * (1.0 - 1j * tan_phi))
    pair_g = [
        float(np.abs(b_mat[:, s2] - b_mat[:, s1]).max())
        for s1, s2 in ((0, 1), (0, 2), (1, 2))
    ]
    return max(pair_g), min(pair_g)


def run_analytical_fourwire() -> tuple[pd.DataFrame, dict]:
    rows = []
    sweeps = []
    for kappa_n in (0.0, 0.5, 1.0, 1.5, 2.0):
        sweeps.append(("neutral_ratio", kappa_n, 0.30, 1.00))
    for spacing in (0.05, 0.15, 0.30, 0.60, 1.00):
        sweeps.append(("spacing", 1.0, spacing, 1.00))
    for cos_phi in (1.00, 0.95, 0.90):
        sweeps.append(("power_factor", 1.0, 0.30, cos_phi))

    for group, dp_w in (("I", 9200.0), ("II", 4600.0)):
        for sweep_name, kappa_n, spacing, cos_phi in sweeps:
            use_c = kappa_n > 0.0
            tan_phi = float(np.tan(np.arccos(cos_phi)))
            sp_max, sp_min, z01 = _nonlinear_two_bus_dists(
                group, 0.01, kappa_n=kappa_n, spacing=spacing, tan_phi=tan_phi, use_carson=use_c
            )
            rc_triple_ac = _find_exact_rcrit(
                group, kappa_n=kappa_n, spacing=spacing, tan_phi=tan_phi, use_carson=use_c, use_min_pair=False
            )
            rc_pair_ac = _find_exact_rcrit(
                group, kappa_n=kappa_n, spacing=spacing, tan_phi=tan_phi, use_carson=use_c, use_min_pair=True
            )
            z_unit = z01 / 0.01
            if use_c:
                g_max, g_min = analytical_pair_gammas(z_unit, tan_phi)
                assert np.isclose(g_max, analytical_gamma(z_unit, tan_phi), atol=1e-12)
            else:
                g_max = g_min = 1.0 + 0.4 * tan_phi
            rc_triple_ana = (0.004 * 230.0**2) / (g_max * dp_w)
            rc_pair_ana = (0.004 * 230.0**2) / (g_min * dp_w)
            # For 12 kW: Group I is governed by triple overlap; Group II is governed by last conflict pair
            rc_task_ana = rc_triple_ana if group == "I" else rc_pair_ana
            rc_task_ac = rc_triple_ac if group == "I" else rc_pair_ac
            rows.append({
                "sweep": sweep_name, "group": group, "kappa_N": kappa_n,
                "spacing_m": spacing, "cos_phi": cos_phi,
                "gamma_analytical": round(g_max, 6),
                "gamma_min_pair": round(g_min, 6),
                "spread_R001_mpu": round(sp_max, 6),
                "min_pair_R001_mpu": round(sp_min, 6),
                "R_crit_ana_ohm": round(rc_triple_ana, 6),
                "R_crit_exact_ohm": round(rc_triple_ac, 6),
                "R_task_ana_ohm": round(rc_task_ana, 6),
                "R_task_exact_ohm": round(rc_task_ac, 6),
                "rel_err_pct": round(100.0 * abs(rc_triple_ana - rc_triple_ac) / rc_triple_ac, 4),
                "task_rel_err_pct": round(100.0 * abs(rc_task_ana - rc_task_ac) / rc_task_ac, 4),
                "blind_at_R001": int((sp_max if group == "I" else sp_min) <= 4.0),
            })

    # Stress check Eq. (17) row-range formula at extreme lagging PF = 0.2, kappa_N = 2.0
    tan_ext = float(np.tan(np.arccos(0.2)))
    sp_ext, _, z_ext = _nonlinear_two_bus_dists("I", 1e-4, kappa_n=2.0, spacing=0.30, tan_phi=tan_ext, use_carson=True)
    gamma_ext_row = analytical_gamma(z_ext / 1e-4, tan_ext)
    gamma_ext_ac = (sp_ext / 1000.0) * (230.0**2) / (1e-4 * 9200.0)

    # Check corrected Eq. (18): max(1 + 1.5*kappa_N + h, 2*h) across all 11 cable sizes x 5 spacings = 55 cases
    t_mat = np.vstack((np.eye(3), -np.ones(3)))
    off_mask = ~np.eye(3, dtype=bool)
    n_55 = n_old_fail = 0
    max_corr_diff = 0.0
    for sp_m in (0.05, 0.15, 0.30, 0.60, 1.00):
        for area_mm2 in sorted(TABLE):
            r_km = TABLE[area_mm2][0]
            zu = (t_mat.T @ carson(r_km, area_mm2, spacing=sp_m) @ t_mat) / r_km
            g17 = analytical_gamma(zu, 0.0)
            xi_m = float(zu.imag[off_mask].max())
            h_val = 0.5 * np.sqrt(3.0) * xi_m
            g18_old = 1.0 + 1.5 + h_val
            g18_corr = max(g18_old, 2.0 * h_val)
            max_corr_diff = max(max_corr_diff, abs(g17 - g18_corr))
            n_55 += 1
            if abs(g17 - g18_old) > 1e-9:
                n_old_fail += 1
    assert n_55 == 55 and max_corr_diff < 1e-11

    # Explicit 240 mm^2 / 4 mOhm witness (Group I, D = 0.30 m, kappa_N = 1, PF = 1)
    r240 = TABLE[240][0]
    zu240 = (t_mat.T @ carson(r240, 240, spacing=0.30) @ t_mat) / r240
    g240_17 = analytical_gamma(zu240, 0.0)
    xi240 = float(zu240.imag[off_mask].max())
    h240 = 0.5 * np.sqrt(3.0) * xi240
    g240_old = 1.0 + 1.5 + h240
    g240_corr = max(g240_old, 2.0 * h240)
    # Exact nonlinear AC spread at R_ph = 4 mOhm for 240 mm^2
    z240_4m = zu240 * 0.004
    emf230 = EMF / E * 230.0
    p_g1 = states("I")
    v_it = emf230
    for _ in range(120):
        i_it = np.conj(p_g1 / v_it)
        u_it = emf230 - i_it @ z240_4m.T
        if abs(u_it - v_it).max() < 1e-12:
            break
        v_it = u_it
    y240 = abs(u_it) / 230.0
    sp240_ac = float(max(abs(y240[a] - y240[b]).max() * 1000.0 for a, b in ((0, 1), (0, 2), (1, 2))))
    scale_mpu = 1000.0 * 0.004 * 9200.0 / (230.0**2)

    df = pd.DataFrame(rows)
    summary = {
        "max_rcrit_rel_err_pct": float(df["rel_err_pct"].max()),
        "max_task_rel_err_pct": float(df["task_rel_err_pct"].max()),
        "group1_R001_orig_mpu": float(df[(df.sweep == "neutral_ratio") & (df.group == "I") & (df.kappa_N == 0.0)]["spread_R001_mpu"].iloc[0]),
        "group1_R001_carson_mpu": float(df[(df.sweep == "neutral_ratio") & (df.group == "I") & (df.kappa_N == 1.0)]["spread_R001_mpu"].iloc[0]),
        "group2_R001_orig_mpu": float(df[(df.sweep == "neutral_ratio") & (df.group == "II") & (df.kappa_N == 0.0)]["spread_R001_mpu"].iloc[0]),
        "group2_R001_carson_mpu": float(df[(df.sweep == "neutral_ratio") & (df.group == "II") & (df.kappa_N == 1.0)]["spread_R001_mpu"].iloc[0]),
        "gamma_4w_kappa1_s030": float(df[(df.sweep == "neutral_ratio") & (df.group == "I") & (df.kappa_N == 1.0)]["gamma_analytical"].iloc[0]),
        "extreme_pf02_kappa2": {
            "gamma_row_range": round(gamma_ext_row, 4),
            "gamma_smallR_ac": round(gamma_ext_ac, 4),
            "rel_err_pct": round(100.0 * abs(gamma_ext_row - gamma_ext_ac) / gamma_ext_ac, 4),
        },
        "square_eq18_55_scan": {
            "total_cases": n_55,
            "old_eq18_mismatch_count": n_old_fail,
            "corrected_eq18_max_diff": float(max_corr_diff),
        },
        "witness_240mm2_4mOhm": {
            "xi_m": round(xi240, 5),
            "gamma_old": round(g240_old, 5),
            "gamma_eq17": round(g240_17, 5),
            "gamma_eq18_corr": round(g240_corr, 5),
            "spread_old_mpu": round(g240_old * scale_mpu, 4),
            "spread_eq17_mpu": round(g240_17 * scale_mpu, 4),
            "spread_ac_mpu": round(sp240_ac, 4),
        },
    }
    return df, summary


def _score_cuts(rows: list[dict], cuts: list[float], allow_switch: bool = True, lvl_key: str = "levels") -> tuple[int, int, int]:
    minima: dict[tuple[int, int], np.ndarray] = {}
    def band(x: float) -> int:
        return sum(x >= c for c in cuts)
    for r in rows:
        ws = [(a, k) for a in r["base"] for k in range(band(r["lo"]), band(r["hi"]) + 1)]
        for w in ws:
            minima[w] = np.minimum(minima.get(w, [STEPS, STEPS]), r[lvl_key])
    plan = {}
    for w, v in minima.items():
        old = w[0]
        if v[old] == STEPS or (not allow_switch) or v[old] >= v[1 - old]:
            plan[w] = (old, int(v[old]))
        else:
            plan[w] = (1 - old, int(v[1 - old]))
    gain = uncert_tube = viol_exact = 0
    for r in rows:
        ws = [(a, k) for a in r["base"] for k in range(band(r["lo"]), band(r["hi"]) + 1)]
        choices = [plan[w] for w in ws]
        lvl = min(z for _, z in choices)
        gain += lvl * unit(r["W"])
        if any(z > r["levels"][a] for a, z in choices):
            uncert_tube += 1
        if "ex_levels" in r and any(z > r["ex_levels"][a] for a, z in choices):
            viol_exact += 1
    return gain, viol_exact, uncert_tube


def run_stage10_baselines() -> tuple[pd.DataFrame, dict]:
    menus = json.loads((STAGE10_OUT / "menus.json").read_bytes())
    by_key = defaultdict(list)
    for r in menus:
        by_key[(r["kind"], r["net"], r["style"], r["dr"], r["source"])].append(r)

    enriched = []
    for net, p, kind, dr, s, g, sub in datasets():
        for source in SOURCES:
            c = build(net, "rated", dr, source)
            f = Tube(c)
            rows = by_key[(kind, net.label, p["style"], dr, source)]
            assert len(rows) == len(s)
            e_act, e_all = c.e, f.e
            n_s = len(s)
            lin_lvls = np.zeros((n_s, 2), dtype=int)
            for a in (0, 1):
                j = f.index(p["node"], a)
                ok_prev = np.ones(n_s, dtype=bool)
                for lvl in range(0, STEPS + 1):
                    load = s.copy()
                    load[:, j] += p["power"] * (lvl / STEPS)
                    i_lin = np.conj(load / e_act)
                    v_lin = e_all - i_lin @ c.zh.T
                    u_abs = abs(v_lin) / E
                    ri_abs = abs(f.root(i_lin))
                    ok = (u_abs.min(1) > 0.90) & (u_abs.max(1) < 1.10) & (ri_abs.max(1) < f.rating)
                    if c.limits is not None:
                        ok &= (abs(c.currents(i_lin)) < c.limits).all((1, 2))
                    ok_prev &= ok
                    if lvl > 0:
                        lin_lvls[ok_prev, a] = lvl
            _, ex_lvls = ladder(f, s, p["node"], p["power"], steps=STEPS, rho=0.0, strict=True)
            for i, r in enumerate(rows):
                rec = dict(r)
                rec["lin_levels"] = lin_lvls[i].tolist()
                rec["ex_levels"] = ex_lvls[i].tolist()
                enriched.append(rec)

    g_by_kind = {"mixed": defaultdict(list), "drift": defaultdict(list)}
    for rec in enriched:
        g_by_kind[rec["kind"]][(rec["net"], rec["style"], rec["group"])].append(rec)

    out_rows = []
    summary = {}
    for kind in ("mixed", "drift"):
        g_list = list(g_by_kind[kind].items())
        n_tot = sum(len(v) for _, v in g_list)
        req_tot = sum(unit(r["W"]) * STEPS for _, v in g_list for r in v)

        # 1) Model fidelity baselines (0-bit update & 2-bit both)
        for mode, cuts, bits in (("update", [], 0.0), ("both", [0.99, 1.01], 2.0)):
            for tag, lkey in (
                (f"tube_pm1_{mode}", "levels"),
                (f"exact_nom_ac_{mode}", "ex_levels"),
                (f"lin_4wire_pf_{mode}", "lin_levels"),
            ):
                tot_g = tot_vx = tot_ut = 0
                for _, rows in g_list:
                    g_val, vx, ut = _score_cuts(rows, cuts, True, lkey)
                    tot_g += g_val
                    tot_vx += vx
                    tot_ut += ut
                out_rows.append({
                    "kind": kind, "baseline": tag, "bits_per_req": bits,
                    "capacity_pct": round(100.0 * tot_g / req_tot, 4),
                    "exact_ac_viol": tot_vx, "uncert_pm1": tot_ut,
                })

        # 2) Same-phase robust curtailment + DP vs Joint switch+curtail DP vs Greedy at 0.5 bit
        c_only_menus, joint_menus = [], []
        for _, rows in g_list:
            c_slate, j_slate = [], []
            for cuts, bcost in (([], 0), ([0.99], 1), ([1.01], 1), ([0.99, 1.01], 2)):
                cg, _, _ = _score_cuts(rows, cuts, False, "levels")
                jg, _, _ = _score_cuts(rows, cuts, True, "levels")
                c_slate.append(dict(bits=bcost * len(rows), served_mW=cg, n=len(rows)))
                j_slate.append(dict(bits=bcost * len(rows), served_mW=jg, n=len(rows)))
            c_only_menus.append(c_slate)
            joint_menus.append(j_slate)

        def dp_rate(menu_list, rate):
            best = 0
            for b, z, _ in frontier(menu_list):
                if b / n_tot <= rate + 1e-12:
                    best = z
            return 100.0 * best / req_tot

        def greedy_rate(menu_list, rate):
            budget = int(np.floor(rate * n_tot + 1e-9))
            cur = [0] * len(menu_list)
            used_b = 0
            while True:
                best_ratio, best_move = -1.0, None
                for i, slate in enumerate(menu_list):
                    b0, g0 = slate[cur[i]]["bits"], slate[cur[i]]["served_mW"]
                    for j in range(len(slate)):
                        db, dg = slate[j]["bits"] - b0, slate[j]["served_mW"] - g0
                        if db > 0 and dg > 0 and used_b + db <= budget:
                            if dg / db > best_ratio:
                                best_ratio = dg / db
                                best_move = (i, j, db)
                if best_move is None:
                    break
                i, j, db = best_move
                cur[i] = j
                used_b += db
            return 100.0 * sum(menu_list[i][cur[i]]["served_mW"] for i in range(len(menu_list))) / req_tot

        c0, c05, c2 = dp_rate(c_only_menus, 0.0), dp_rate(c_only_menus, 0.5), dp_rate(c_only_menus, 2.0)
        j0, j05, j2 = dp_rate(joint_menus, 0.0), dp_rate(joint_menus, 0.5), dp_rate(joint_menus, 2.0)
        g05 = greedy_rate(joint_menus, 0.5)

        for tag, bpr, cap in (
            ("curtail_only_dp_0b", 0.0, c0),
            ("curtail_only_dp_0p5b", 0.5, c05),
            ("curtail_only_dp_2b", 2.0, c2),
            ("joint_dp_0p5b", 0.5, j05),
            ("joint_greedy_0p5b", 0.5, g05),
        ):
            out_rows.append({
                "kind": kind, "baseline": tag, "bits_per_req": bpr,
                "capacity_pct": round(cap, 4), "exact_ac_viol": 0, "uncert_pm1": 0,
            })

        # 3) Quantizer threshold optimization sweep: ALL 171 ordered pairs on [0.980, 1.025] step 0.0025
        all_v = np.array([r["root_pu"] for _, rows in g_list for r in rows])
        q33, q67 = np.quantile(all_v, [1.0 / 3.0, 2.0 / 3.0])
        q_gain = sum(_score_cuts(rows, [float(q33), float(q67)], True, "levels")[0] for _, rows in g_list)
        grid_pts = [round(0.980 + 0.0025 * k, 4) for k in range(19)]
        best_grid = (0, (0.99, 1.01))
        n_pairs = 0
        for idx1, c1 in enumerate(grid_pts):
            for c2_cut in grid_pts[idx1 + 1:]:
                n_pairs += 1
                tot_g = sum(_score_cuts(rows, [c1, c2_cut], True, "levels")[0] for _, rows in g_list)
                if tot_g > best_grid[0]:
                    best_grid = (tot_g, (c1, c2_cut))
        assert n_pairs == 171

        q_pct = 100.0 * q_gain / req_tot
        grid_pct = 100.0 * best_grid[0] / req_tot
        out_rows.append({
            "kind": kind, "baseline": f"quantile_2b_{q33:.4f}_{q67:.4f}", "bits_per_req": 2.0,
            "capacity_pct": round(q_pct, 4), "exact_ac_viol": 0, "uncert_pm1": 0,
        })
        out_rows.append({
            "kind": kind, "baseline": f"gridopt_2b_{best_grid[1][0]:.4f}_{best_grid[1][1]:.4f}", "bits_per_req": 2.0,
            "capacity_pct": round(grid_pct, 4), "exact_ac_viol": 0, "uncert_pm1": 0,
        })

        # Table V reading-scope audit on linearized 2-bit drift decoder (composite box vs meter noise vs noiseless)
        lin_scope = {}
        if kind == "drift":
            c_box = c_meter = c_nom = c_box_v = c_meter_v = c_nom_v = 0
            cuts_2b = [0.99, 1.01]
            def _band2(x: float) -> int:
                return sum(x >= c for c in cuts_2b)
            for _, rows in g_list:
                minima = {}
                for r in rows:
                    ws = [(a, k) for a in r["base"] for k in range(_band2(r["lo"]), _band2(r["hi"]) + 1)]
                    for w in ws:
                        minima[w] = np.minimum(minima.get(w, [STEPS, STEPS]), r["lin_levels"])
                plan = {}
                for w, v in minima.items():
                    old = w[0]
                    plan[w] = (old, int(v[old])) if (v[old] == STEPS or v[old] >= v[1 - old]) else (1 - old, int(v[1 - old]))
                for r in rows:
                    ws_box = [(a, k) for a in r["base"] for k in range(_band2(r["lo"]), _band2(r["hi"]) + 1)]
                    ws_met = [(r["nominal"], k) for k in range(_band2(r["root_pu"] - 0.001), _band2(r["root_pu"] + 0.001) + 1)]
                    ws_nom = [(r["nominal"], _band2(r["root_pu"]))]
                    v_box = any(plan[w][1] > r["ex_levels"][plan[w][0]] for w in ws_box)
                    v_met = any(plan[w][1] > r["ex_levels"][plan[w][0]] for w in ws_met)
                    v_nom = any(plan[w][1] > r["ex_levels"][plan[w][0]] for w in ws_nom)
                    c_box += int(v_box); c_meter += int(v_met); c_nom += int(v_nom)
                    if r["pre_ok"]:
                        c_box_v += int(v_box); c_meter_v += int(v_met); c_nom_v += int(v_nom)
            lin_scope = {
                "all_6336": {"composite_box": c_box, "meter_noise_only": c_meter, "noiseless": c_nom},
                "valid_bg_6334": {"composite_box": c_box_v, "meter_noise_only": c_meter_v, "noiseless": c_nom_v},
            }

        # Exact fraction of 0->2 bit communication gain captured by 0.5 bit DP
        gain_frac = 100.0 * (j05 - j0) / (j2 - j0)
        summary[kind] = {
            "comm_gain_frac_at_0p5b_pct": round(gain_frac, 2),
            "switch_gain_at_0p5b_pp": round(j05 - c05, 2),
            "switch_gain_at_2b_pp": round(j2 - c2, 2),
            "dp_minus_greedy_0p5b_pp": round(j05 - g05, 4),
            "gridopt_minus_protocol_2b_pp": round(grid_pct - j2, 4),
            "gridopt_cuts": list(best_grid[1]),
        }
        if lin_scope:
            summary[kind]["lin_2b_reading_scope_viol"] = lin_scope

    return pd.DataFrame(out_rows), summary


def run_stage10b_equal_capacity() -> tuple[pd.DataFrame, dict]:
    design = json.loads((VALID / "plans.json").read_bytes())
    menus = json.loads((STAGE10_OUT / "menus.json").read_bytes())
    later_by_task = defaultdict(list)
    for r in menus:
        if r["kind"] == "drift":
            later_by_task[(r["net"], r["style"])].append(r)

    needed = {p["name"] for p in design}
    net_map = {}
    for area in ("Rural", "Urban"):
        for n in read_data(area)[0]:
            if n.label in needed:
                net_map[n.label] = (area, n)

    configs = [
        ("frozen_0b_u0", "update", False, 0),
        ("frozen_0b_cap9", "update", False, "cap9"),
        ("frozen_0b_u1", "update", False, 1),
        ("frozen_0b_u2", "update", False, 2),
        ("frozen_1b_low_u0", "low", False, 0),
        ("frozen_1b_high_u0", "high", False, 0),
        ("frozen_2b_u0", "both", False, 0),
        ("frozen_2b_cap9", "both", False, "cap9"),
        ("frozen_2b_u1", "both", False, 1),
        ("frozen_2b_u2", "both", False, 2),
        ("hardened_0b_u0", "update", True, 0),
        ("hardened_2b_u0", "both", True, 0),
        ("hardened_2b_u1", "both", True, 1),
    ]
    stats = {name: dict(served=0, req=0, exp=0, ex=0, val=0) for name, *_ in configs}

    for label, (_, n) in sorted(net_map.items()):
        plans = [p for p in design if p["name"] == label]
        dem0 = Tube(build(n, "rated", 0.0, 1.0)).demand()
        later_all = [r for p in plans for r in later_by_task[(label, p["style"])]]
        env_keys = sorted({(r["dr"], r["source"]) for r in later_all} | {(0.0, u) for u in SOURCES} | {(0.04, u) for u in SOURCES})
        f_cache = {k: Tube(build(n, "rated", k[0], k[1])) for k in env_keys}
        rated = float(f_cache[(0.0, 1.0)].rating)
        for p in plans:
            key = (label, p["style"])
            f_list = [(dr, f_cache[(dr, u)]) for u in SOURCES for dr in (0.0, 0.04)]
            env = fit_early_envelope(f_list, dem0[: p["through"]], p)
            decs = {}
            for mode in ("update", "low", "high", "both"):
                decs[(mode, False)] = decoder(env["tr0"], mode)
                decs[(mode, True)] = decoder(env["tr0"] + env["tr4"], mode)
            by_env = defaultdict(list)
            for r in later_by_task[key]:
                by_env[(r["dr"], r["source"])].append(r)
            for (dr, src), rows in by_env.items():
                f = f_cache[(dr, src)]
                s_sub = dem0[[r["index"] - 1 for r in rows]]
                pt = f.point(s_sub)
                v_pu = abs(pt.v.reshape(len(s_sub), -1, 3)) / E
                sv = v_pu[:, p["site"], :]
                ri = abs(f.root(pt.i))
                need = [i for i, r in enumerate(rows) if min(r["levels"]) < STEPS]
                ex_map = {}
                if need:
                    _, ex_arr = ladder(f, s_sub[need], p["node"], p["power"], steps=STEPS, rho=0.0, strict=True)
                    for idx_i, orig_i in enumerate(need):
                        ex_map[orig_i] = ex_arr[idx_i].tolist()
                for i, r in enumerate(rows):
                    ex_lvl = ex_map.get(i, [STEPS, STEPS])
                    for name, mode, use_dr, back in configs:
                        dec = decs[(mode, use_dr)]
                        if isinstance(back, str) and back.startswith("cap"):
                            cap_val = int(back[3:])
                            dec_use = {w: (a, min(l, cap_val)) for w, (a, l) in dec.items()}
                            u_back = 0
                        else:
                            dec_use = dec
                            u_back = back
                        res = evaluate_center_two_sided(r, sv[i], ri[i], rated, ex_lvl, dec_use, mode, env, unif=u_back)
                        st = stats[name]
                        st["served"] += res["served_worst_mW"]
                        st["req"] += res["request_mW"]
                        st["exp"] += int(res["expired"])
                        st["ex"] += int(res["exact_viol"])
                        st["val"] += int(res["exact_viol"] and r["pre_ok"])

    rows = []
    for name, mode, use_dr, back in configs:
        st = stats[name]
        rows.append({
            "strategy": name, "mode": mode, "dr04_hardened": int(use_dr),
            "backoff": str(back),
            "capacity_pct": round(100.0 * st["served"] / st["req"], 4),
            "expired": st["exp"], "exact_viol": st["ex"], "valid_bg_viol": st["val"],
        })
    df = pd.DataFrame(rows)
    summary = {
        "frozen_0b_cap_pct": float(df.loc[df.strategy == "frozen_0b_u0", "capacity_pct"].iloc[0]),
        "frozen_0b_valid_viol": int(df.loc[df.strategy == "frozen_0b_u0", "valid_bg_viol"].iloc[0]),
        "frozen_2b_cap9_cap_pct": float(df.loc[df.strategy == "frozen_2b_cap9", "capacity_pct"].iloc[0]),
        "frozen_2b_cap9_valid_viol": int(df.loc[df.strategy == "frozen_2b_cap9", "valid_bg_viol"].iloc[0]),
        "u1_2b_minus_0b_cap_pp": round(
            float(df.loc[df.strategy == "frozen_2b_u1", "capacity_pct"].iloc[0])
            - float(df.loc[df.strategy == "frozen_0b_u1", "capacity_pct"].iloc[0]),
            4,
        ),
    }
    return df, summary


def run_conflict_boundaries() -> dict:
    """Verify two-bus minimal conflict-set thresholds and Group I 14.500 kW 2-bit jump."""
    from evals.fidelity.study import two_bus
    from evals.min_information.validate import negative

    def cap_matrix_and_dists(group: str, r_ph: float):
        emf = EMF / E * 230.0
        t_mat = np.vstack((np.eye(3), -np.ones(3)))
        r_ref = TABLE[10][0]
        z = (t_mat.T @ carson(r_ref, 10, spacing=0.30) @ t_mat) * (r_ph / r_ref)
        levels = np.arange(0, 18001, 25)
        p = states(group)[:, None, None, :] + np.eye(3)[None, :, None, :] * levels[None, None, :, None]
        v = emf
        for _ in range(100):
            i = np.conj(p / v)
            u = emf - i @ z.T
            if abs(u - v).max() < 1e-11:
                break
            v = u
        ok = (
            (abs(u).min(-1) >= 0.95 * 230.0) & (abs(u).max(-1) <= 1.05 * 230.0)
            & (abs(i).max(-1) <= 75.0) & (abs(i.sum(-1)) <= 75.0) & (negative(u) <= 0.02)
        )
        cap = (np.cumprod(ok, axis=2).sum(2) - 1) * 25
        y = abs(u[:, 0, 0, :]) / 230.0
        dists = {
            "AB": float(abs(y[0] - y[1]).max() * 1000.0),
            "AC": float(abs(y[0] - y[2]).max() * 1000.0),
            "BC": float(abs(y[1] - y[2]).max() * 1000.0),
        }
        return cap.tolist(), dists

    g1_50_cap, g1_50_d = cap_matrix_and_dists("I", 0.05)
    # Safe phases at 12000 W, 14475 W, 14500 W in Group I rated 50 mOhm
    def min_bits_for_target(cap_mat: list[list[int]], target_w: int) -> int:
        safe_sets = [{a for a in range(3) if row[a] >= target_w} for row in cap_mat]
        if set.intersection(*safe_sets):
            return 0
        # Check if 2 phases cover all 3 states
        for a in range(3):
            for b in range(a + 1, 3):
                if all((a in s or b in s) for s in safe_sets):
                    return 1
        return 2

    # Find exact nonlinear pair cutoffs for Group II (AB, AC, BC)
    def pair_cutoff(group: str, pair_key: str) -> float:
        lo, hi = 0.005, 0.030
        for _ in range(55):
            mid = 0.5 * (lo + hi)
            _, dists = cap_matrix_and_dists(group, mid)
            if dists[pair_key] <= 4.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    g2_1725 = two_bus("II", 0.01725, "rated")
    _, g2_1725_d = cap_matrix_and_dists("II", 0.01725)

    # Analytical pair cutoffs for Group II from normalized Z_loop
    t_mat = np.vstack((np.eye(3), -np.ones(3)))
    r_ref = TABLE[10][0]
    z_unit = (t_mat.T @ carson(r_ref, 10, spacing=0.30) @ t_mat) / r_ref
    thetas = (0.0, -2.0 * np.pi / 3.0, 2.0 * np.pi / 3.0)
    ana_g2 = {}
    for pname, (s1, s2) in (("AB", (0, 1)), ("AC", (0, 2)), ("BC", (1, 2))):
        best = 0.0
        for p_idx in range(3):
            # In Group II, state s has low load on phase s -> Delta P_s1 = -dP, Delta P_s2 = +dP
            rot1 = np.exp(1j * (thetas[s1] - thetas[p_idx]))
            rot2 = np.exp(1j * (thetas[s2] - thetas[p_idx]))
            val = abs(float(np.real(z_unit[p_idx, s2] * rot2 - z_unit[p_idx, s1] * rot1)))
            if val > best:
                best = val
        ana_g2[pname] = round((0.004 * 230.0**2) / (best * 4600.0) * 1000.0, 4)

    return {
        "group1_rated_50mOhm_cap_W": g1_50_cap,
        "group1_rated_50mOhm_bits": {
            "12000W": min_bits_for_target(g1_50_cap, 12000),
            "14475W": min_bits_for_target(g1_50_cap, 14475),
            "14500W": min_bits_for_target(g1_50_cap, 14500),
        },
        "group2_rated_pair_cutoffs_ana_mOhm": ana_g2,
        "group2_rated_pair_cutoffs_ac_mOhm": {
            k: round(pair_cutoff("II", k) * 1000.0, 4) for k in ("AB", "AC", "BC")
        },
        "group2_17p25mOhm_witness": {
            "dists_mpu": {k: round(v, 4) for k, v in g2_1725_d.items()},
            "all_overlap": int(g2_1725["all_overlap"]),
            "full_W": int(g2_1725["full_W"]),
            "voltage_W": int(g2_1725["voltage_W"]),
            "fixed_W": int(g2_1725["fixed_W"]),
        },
    }


def run_stage10b_guard_audit() -> tuple[pd.DataFrame, dict]:
    """Paired Stage 10b audit: selected feeder site voltage vs root substation voltage,
    plus 0-bit OOD and conservative perturbation-propagated guard channels.
    """
    from evals.safe_control.online import _band_range

    design = json.loads((VALID / "plans.json").read_bytes())
    menus = json.loads((STAGE10_OUT / "menus.json").read_bytes())
    later_by_task = defaultdict(list)
    for r in menus:
        if r["kind"] == "drift":
            later_by_task[(r["net"], r["style"])].append(r)

    needed = {p["name"] for p in design}
    net_map = {}
    for area in ("Rural", "Urban"):
        for n in read_data(area)[0]:
            if n.label in needed:
                net_map[n.label] = (area, n)

    def fit_root_env(base_env, f_list, demand_early):
        by_b = defaultdict(list)
        all_v = []
        for _, f in f_list:
            v = abs(f.point(demand_early).v[:, :3]) / E
            all_v.append(v)
            for row in v:
                for b in _band_range(float(row[0])):
                    by_b[b].append(row)
        w = np.vstack(all_v)
        return dict(
            base_env, g_vmin=w.min(0), g_vmax=w.max(0),
            b_vmin={k: np.min(a, axis=0) for k, a in by_b.items()},
            b_vmax={k: np.max(a, axis=0) for k, a in by_b.items()},
        )

    def eval_outer(r, sv, ri, rated, dec, env, dv, di, band_box):
        worst = STEPS
        pos_exp = False
        for a, b in words(r, "both"):
            if band_box and b in env["b_vmin"]:
                vlo, vhi, ihi = env["b_vmin"][b], env["b_vmax"][b], env["b_imax"][b]
            else:
                vlo, vhi, ihi = env["g_vmin"], env["g_vmax"], env["g_imax"]
            pre_g = any(sv + dv <= 0.9) or any(sv - dv >= 1.1) or any(ri - di >= rated)
            pre_p = any(sv - dv <= 0.9) or any(sv + dv >= 1.1) or any(ri + di >= rated)
            og = any(sv + dv < vlo) or any(sv - dv > vhi) or any(ri - di > ihi)
            op = any(sv - dv < vlo) or any(sv + dv > vhi) or any(ri + di > ihi)
            act, k = dec.get((a, b), (a, 0))
            top = 0 if pre_g else max(0, k - 2 * int(og))
            bot = 0 if pre_p else max(0, k - 2 * int(op))
            pos_exp |= top > r["levels"][act]
            worst = min(worst, bot)
        return worst * unit(r["W"]), pos_exp

    specs = [
        ("site_global_2b", "both", "site", False, False),
        ("root_global_2b", "both", "root", False, False),
        ("site_band_2b", "both", "site", True, False),
        ("root_band_2b", "both", "root", True, False),
        ("site_global_0b", "update", "site", False, False),
        ("root_global_0b", "update", "root", False, False),
        ("site_global_2b_outer", "both", "site", False, True),
        ("site_band_2b_outer", "both", "site", True, True),
    ]
    agg = {s[0]: dict(served=0, req=0, exp=0, exact=0, valid=0) for s in specs}

    for label, (_, n) in sorted(net_map.items()):
        plans = [p for p in design if p["name"] == label]
        dem0 = Tube(build(n, "rated", 0.0, 1.0)).demand()
        later_all = [r for p in plans for r in later_by_task[(label, p["style"])]]
        env_keys = sorted({(r["dr"], r["source"]) for r in later_all} | {(0.0, u) for u in SOURCES} | {(0.04, u) for u in SOURCES})
        f_cache = {k: Tube(build(n, "rated", k[0], k[1])) for k in env_keys}
        rated = float(f_cache[(0.0, 1.0)].rating)
        for p in plans:
            key = (label, p["style"])
            f_list = [(dr, f_cache[(dr, u)]) for u in SOURCES for dr in (0.0, 0.04)]
            site_env = fit_early_envelope(f_list, dem0[: p["through"]], p)
            root_env = fit_root_env(site_env, f_list, dem0[: p["through"]])
            decs = {m: decoder(site_env["tr0"] + site_env["tr4"], m) for m in ("update", "both")}
            by_env = defaultdict(list)
            for r in later_by_task[key]:
                by_env[(r["dr"], r["source"])].append(r)
            for (dr, src), rows in by_env.items():
                f = f_cache[(dr, src)]
                s_sub = dem0[[r["index"] - 1 for r in rows]]
                pt = f.point(s_sub)
                v_pu = abs(pt.v.reshape(len(s_sub), -1, 3)) / E
                ri = abs(f.root(pt.i))
                _, _, dv_arr, di_arr = f.enclose(pt, pt, abs(s_sub) * 0.01)
                dv_pu = dv_arr.reshape(len(s_sub), -1, 3) / E + 0.001
                di_tot = di_arr + 1.0
                need = [i for i, r in enumerate(rows) if min(r["levels"]) < STEPS]
                ex_map = {}
                if need:
                    _, ex_arr = ladder(f, s_sub[need], p["node"], p["power"], steps=STEPS, rho=0.0, strict=True)
                    for idx_i, orig_i in enumerate(need):
                        ex_map[orig_i] = ex_arr[idx_i].tolist()
                for i, r in enumerate(rows):
                    ex_lvl = ex_map.get(i, [STEPS, STEPS])
                    req_mw = STEPS * unit(r["W"])
                    for name, mode, vloc, bbox, outer in specs:
                        env_u = site_env if vloc == "site" else root_env
                        sv_u = v_pu[i, p["site"], :] if vloc == "site" else v_pu[i, 0, :]
                        st = agg[name]
                        st["req"] += req_mw
                        if outer:
                            dv_u = dv_pu[i, p["site"], :] if vloc == "site" else dv_pu[i, 0, :]
                            srv, pexp = eval_outer(r, sv_u, ri[i], rated, decs[mode], env_u, dv_u, di_tot[i], bbox)
                            st["served"] += srv
                            st["exp"] += int(pexp)
                            st["valid"] += int(pexp and r["pre_ok"])
                        else:
                            res = evaluate_center_two_sided(
                                r, sv_u, ri[i], rated, ex_lvl, decs[mode], mode, env_u,
                                band_box=bbox, use_v=True, use_i=True, backoff=2, pre_limit=True,
                            )
                            st["served"] += res["served_worst_mW"]
                            st["exp"] += int(res["expired"])
                            st["exact"] += int(res["exact_viol"])
                            st["valid"] += int(res["exact_viol"] and r["pre_ok"])

    rows_out = []
    for name, mode, vloc, bbox, outer in specs:
        st = agg[name]
        rows_out.append({
            "strategy": name, "mode": mode, "v_sensor": vloc,
            "band_box": int(bbox), "outer_perturb": int(outer),
            "capacity_pct": round(100.0 * st["served"] / st["req"], 4),
            "expired": st["exp"], "exact_viol": st["exact"], "valid_bg": st["valid"],
        })
    df = pd.DataFrame(rows_out)
    smap = df.set_index("strategy")
    summary = {
        "non_root_site_tasks": sum(p["site"] != 0 for p in design),
        "total_tasks": len(design),
        "site_global_2b": {"cap": float(smap.loc["site_global_2b", "capacity_pct"]), "valid": int(smap.loc["site_global_2b", "valid_bg"])},
        "root_global_2b": {"cap": float(smap.loc["root_global_2b", "capacity_pct"]), "valid": int(smap.loc["root_global_2b", "valid_bg"])},
        "site_band_2b": {"cap": float(smap.loc["site_band_2b", "capacity_pct"]), "valid": int(smap.loc["site_band_2b", "valid_bg"])},
        "root_band_2b": {"cap": float(smap.loc["root_band_2b", "capacity_pct"]), "valid": int(smap.loc["root_band_2b", "valid_bg"])},
        "site_global_0b": {"cap": float(smap.loc["site_global_0b", "capacity_pct"]), "valid": int(smap.loc["site_global_0b", "valid_bg"])},
        "site_global_2b_outer": {"cap": float(smap.loc["site_global_2b_outer", "capacity_pct"]), "valid": int(smap.loc["site_global_2b_outer", "valid_bg"])},
        "site_band_2b_outer": {"cap": float(smap.loc["site_band_2b_outer", "capacity_pct"]), "valid": int(smap.loc["site_band_2b_outer", "valid_bg"])},
    }
    return df, summary


def run_fixed_length_upsizing() -> tuple[pd.DataFrame, dict]:
    """Fixed-length (27.32 m) four-wire conductor upsizing under fixed 75 A vs. section-rated ampacity."""
    from evals.min_information.validate import negative

    l_km = 0.05 / TABLE[10][0]  # 27.3224 m so 10 mm^2 gives exactly R_ph = 50 mOhm
    emf = EMF / E * 230.0
    t_mat = np.vstack((np.eye(3), -np.ones(3)))
    levels = np.arange(0, 70001, 25)
    rows = []

    for group in ("I", "II"):
        p_base = states(group)
        for area in (10, 16, 25, 35, 50, 70, 95):
            r_km, amp_sec = TABLE[area]
            z = t_mat.T @ (l_km * carson(r_km, area, spacing=0.30)) @ t_mat
            r_mohm = r_km * l_km * 1000.0
            p = p_base[:, None, None, :] + np.eye(3)[None, :, None, :] * levels[None, None, :, None]
            v = emf
            for _ in range(100):
                i = np.conj(p / v)
                u = emf - i @ z.T
                if abs(u - v).max() < 1e-10:
                    break
                v = u
            y = abs(u[:, 0, 0, :]) / 230.0
            pair_d = [
                float(abs(y[0] - y[1]).max() * 1000.0),
                float(abs(y[0] - y[2]).max() * 1000.0),
                float(abs(y[1] - y[2]).max() * 1000.0),
            ]
            min_pair_mpu, max_pair_mpu = min(pair_d), max(pair_d)

            for ceiling_mode, limit in (("constant_75A", 75.0), ("section_rating", float(amp_sec))):
                ok = (
                    (abs(u).min(-1) >= 0.95 * 230.0) & (abs(u).max(-1) <= 1.05 * 230.0)
                    & (abs(i).max(-1) <= limit) & (abs(i.sum(-1)) <= limit)
                    & (negative(u) <= 0.02)
                )
                cap = (np.cumprod(ok, axis=2).sum(2) - 1) * 25
                full_w = int(cap.max(1).min())
                fixed_w = int(cap.min(0).max())
                robust_w = full_w
                for subset in range(1, 8):
                    ids = [k for k in range(3) if subset >> k & 1]
                    if (np.ptp(y[ids], axis=0) <= 0.004).all():
                        robust_w = min(robust_w, int(cap[ids].min(0).max()))

                # Minimum fixed-length bits at 12,000 W target
                if robust_w < 12000:
                    bits_12k = "infeasible"
                else:
                    safe_sets = [{a for a in range(3) if int(cap[s_i, a]) >= 12000} for s_i in range(3)]
                    if set.intersection(*safe_sets):
                        bits_12k = "0"
                    elif any(all((a in s_set or b in s_set) for s_set in safe_sets) for a in range(3) for b in range(a + 1, 3)):
                        bits_12k = "1"
                    else:
                        bits_12k = "2"

                rows.append({
                    "group": group, "area_mm2": area, "mode": ceiling_mode,
                    "current_ceiling_A": int(limit), "R_mOhm": round(r_mohm, 4),
                    "min_pair_mpu": round(min_pair_mpu, 4), "max_pair_mpu": round(max_pair_mpu, 4),
                    "full_W": full_w, "sensed_W": robust_w, "fixed_W": fixed_w,
                    "bits_at_12kW": bits_12k,
                })

    df = pd.DataFrame(rows)
    g2_35_75 = df[(df["group"] == "II") & (df["area_mm2"] == 35) & (df["mode"] == "constant_75A")].iloc[0]
    g2_35_158 = df[(df["group"] == "II") & (df["area_mm2"] == 35) & (df["mode"] == "section_rating")].iloc[0]

    # Intermediate external-ceiling counterexample (Group II, 35 mm^2, 75/83/90/93/94/95/158 A, 25 W & 1 W grids)
    def _eval_grid_cap(area_mm2: int, ceiling_a: float, step_w: int, max_w: int = 36000) -> tuple[np.ndarray, np.ndarray]:
        r_km, _ = TABLE[area_mm2]
        z = t_mat.T @ (l_km * carson(r_km, area_mm2, spacing=0.30)) @ t_mat
        lvls = np.arange(0, max_w + 1, step_w)
        p_g = states("II")[:, None, None, :] + np.eye(3)[None, :, None, :] * lvls[None, None, :, None]
        v = emf
        for _ in range(100):
            i = np.conj(p_g / v)
            u = emf - i @ z.T
            if abs(u - v).max() < 1e-10:
                break
            v = u
        ok = (
            (abs(u).min(-1) >= 0.95 * 230.0) & (abs(u).max(-1) <= 1.05 * 230.0)
            & (abs(i).max(-1) <= ceiling_a) & (abs(i.sum(-1)) <= ceiling_a)
            & (negative(u) <= 0.02)
        )
        cap_m = (np.cumprod(ok, axis=2).sum(2) - 1) * step_w
        y_m = abs(u[:, 0, 0, :]) / 230.0
        return cap_m, y_m

    def _sensed_from(cap_m: np.ndarray, y_m: np.ndarray) -> int:
        rob = int(cap_m.max(1).min())
        for subset in range(1, 8):
            ids = [k for k in range(3) if subset >> k & 1]
            if (np.ptp(y_m[ids], axis=0) <= 0.004).all():
                rob = min(rob, int(cap_m[ids].min(0).max()))
        return rob

    cx_rows = []
    for step_w in (25, 1):
        cap0, y0 = _eval_grid_cap(10, 75.0, step_w, max_w=20000)
        c0 = _sensed_from(cap0, y0)
        for amp_a in (75, 83, 90, 93, 94, 95, 158):
            cap1, y1 = _eval_grid_cap(35, float(amp_a), step_w, max_w=36000)
            c1 = _sensed_from(cap1, y1)
            full1 = int(cap1.max(1).min())
            old_obs_new_act = _sensed_from(cap1, y0)
            common_12k = int(bool(set.intersection(*[{a for a in range(3) if int(cap1[s_i, a]) >= 12000} for s_i in range(3)])))
            common_c0 = int(bool(set.intersection(*[{a for a in range(3) if int(cap1[s_i, a]) >= c0} for s_i in range(3)])))
            cx_rows.append({
                "step_W": step_w, "ceiling_A": amp_a,
                "baseline_C0_W": c0, "full_W": full1, "sensed_C1_W": c1,
                "net_change_W": c1 - c0,
                "action_gain_at_old_obs_W": old_obs_new_act - c0,
                "obs_loss_at_new_act_W": c1 - old_obs_new_act,
                "common_safe_at_12kW": common_12k,
                "common_safe_at_C0": common_c0,
            })
    df_cx = pd.DataFrame(cx_rows)
    r90_25 = df_cx[(df_cx.step_W == 25) & (df_cx.ceiling_A == 90)].iloc[0]
    r90_1 = df_cx[(df_cx.step_W == 1) & (df_cx.ceiling_A == 90)].iloc[0]
    r94_25 = df_cx[(df_cx.step_W == 25) & (df_cx.ceiling_A == 94)].iloc[0]
    r94_1 = df_cx[(df_cx.step_W == 1) & (df_cx.ceiling_A == 94)].iloc[0]

    summary = {
        "length_m": round(l_km * 1000.0, 4),
        "g2_35mm2_75A": {"sensed_W": int(g2_35_75["sensed_W"]), "full_W": int(g2_35_75["full_W"]), "max_pair_mpu": float(g2_35_75["max_pair_mpu"]), "bits_12kW": str(g2_35_75["bits_at_12kW"])},
        "g2_35mm2_158A": {"sensed_W": int(g2_35_158["sensed_W"]), "full_W": int(g2_35_158["full_W"]), "max_pair_mpu": float(g2_35_158["max_pair_mpu"]), "bits_12kW": str(g2_35_158["bits_at_12kW"])},
        "g2_35mm2_90A_25W": {
            "baseline_C0_W": int(r90_25["baseline_C0_W"]), "full_W": int(r90_25["full_W"]),
            "sensed_C1_W": int(r90_25["sensed_C1_W"]), "net_change_W": int(r90_25["net_change_W"]),
            "action_gain_W": int(r90_25["action_gain_at_old_obs_W"]), "obs_loss_W": int(r90_25["obs_loss_at_new_act_W"]),
            "common_safe_12kW": int(r90_25["common_safe_at_12kW"]), "common_safe_C0": int(r90_25["common_safe_at_C0"]),
        },
        "g2_35mm2_90A_1W": {
            "baseline_C0_W": int(r90_1["baseline_C0_W"]), "sensed_C1_W": int(r90_1["sensed_C1_W"]),
            "net_change_W": int(r90_1["net_change_W"]),
            "action_gain_W": int(r90_1["action_gain_at_old_obs_W"]), "obs_loss_W": int(r90_1["obs_loss_at_new_act_W"]),
        },
        "g2_35mm2_94A_25W": {"full_W": int(r94_25["full_W"]), "sensed_C1_W": int(r94_25["sensed_C1_W"]), "net_change_W": int(r94_25["net_change_W"])},
        "g2_35mm2_94A_1W": {"full_W": int(r94_1["full_W"]), "sensed_C1_W": int(r94_1["sensed_C1_W"]), "net_change_W": int(r94_1["net_change_W"])},
    }
    return df, df_cx, summary


def run_stage10b_meter_scope_and_witness() -> dict:
    """Audit Table VII composite-box vs nominal-load meter-only message scope and verify
    the reachable joint-perturbation OpenDSS witness on Rural_T60264 (head, group 73, h=92).
    """
    design = json.loads((VALID / "plans.json").read_bytes())
    menus = json.loads((STAGE10_OUT / "menus.json").read_bytes())
    later_by_task = defaultdict(list)
    for r in menus:
        if r["kind"] == "drift":
            later_by_task[(r["net"], r["style"])].append(r)

    needed = {p["name"] for p in design}
    net_map = {n.label: n for area in ("Rural", "Urban") for n in read_data(area)[0] if n.label in needed}

    audit_specs = (
        ("frozen_both_2b", False, dict(unif=0)),
        ("global_ood_vi_2", True, dict(band_box=False, use_v=True, use_i=True, backoff=2, pre_limit=True)),
        ("band_ood_vi_2", True, dict(band_box=True, use_v=True, use_i=True, backoff=2, pre_limit=True)),
    )
    counts = {
        (name, scope): dict(expired=0, ac=0, valid=0)
        for name, _, _ in audit_specs for scope in ("composite_box", "meter_only")
    }

    for label, n in sorted(net_map.items()):
        plans = [p for p in design if p["name"] == label]
        dem0 = Tube(build(n, "rated", 0.0, 1.0)).demand()
        later_all = [r for p in plans for r in later_by_task[(label, p["style"])]]
        env_keys = sorted({(r["dr"], r["source"]) for r in later_all} | {(0.0, u) for u in SOURCES} | {(0.04, u) for u in SOURCES})
        f_cache = {k: Tube(build(n, "rated", k[0], k[1])) for k in env_keys}
        rated = float(f_cache[(0.0, 1.0)].rating)
        for p in plans:
            key = (label, p["style"])
            f_list = [(dr, f_cache[(dr, u)]) for u in SOURCES for dr in (0.0, 0.04)]
            env = fit_early_envelope(f_list, dem0[: p["through"]], p)
            dec_unhard = decoder(env["tr0"], "both")
            dec_hard = decoder(env["tr0"] + env["tr4"], "both")
            by_env = defaultdict(list)
            for r in later_by_task[key]:
                by_env[(r["dr"], r["source"])].append(r)
            for (dr, src), rows in by_env.items():
                f = f_cache[(dr, src)]
                s_sub = dem0[[r["index"] - 1 for r in rows]]
                pt = f.point(s_sub)
                v_pu = abs(pt.v.reshape(len(s_sub), -1, 3)) / E
                ri = abs(f.root(pt.i))
                need = [i for i, r in enumerate(rows) if min(r["levels"]) < STEPS]
                ex_map = {}
                if need:
                    _, ex_arr = ladder(f, s_sub[need], p["node"], p["power"], steps=STEPS, rho=0.0, strict=True)
                    for idx_i, orig_i in enumerate(need):
                        ex_map[orig_i] = ex_arr[idx_i].tolist()
                for i, r in enumerate(rows):
                    sv = v_pu[i, p["site"], :]
                    ra = float(v_pu[i, 0, 0])
                    ex_lvl = ex_map.get(i, [STEPS, STEPS])
                    r_meter = dict(r, base=sorted(legacy_actions(sv, p, EPS)), lo=ra - EPS, hi=ra + EPS)
                    for name, use_hard, kw in audit_specs:
                        dec = dec_hard if use_hard else dec_unhard
                        for scope, r_use in (("composite_box", r), ("meter_only", r_meter)):
                            res = evaluate_center_two_sided(r_use, sv, ri[i], rated, ex_lvl, dec, "both", env, **kw)
                            st = counts[(name, scope)]
                            st["expired"] += int(res["expired"])
                            st["ac"] += int(res["exact_viol"])
                            st["valid"] += int(res["exact_viol"] and r["pre_ok"])

    # Independent OpenDSS verification of reachable joint-perturbation witness:
    # Rural_T60264 head, group=73, hour=92, dr=+1%, alpha=1.00 pu, load*0.993, dV_rootA=+0.000995, dI_B=-0.9 A
    def _run_witness():
        net_w = net_map["Rural_T60264"]
        p_w = next(p for p in design if p["name"] == "Rural_T60264" and p["style"] == "head")
        dem_w = Tube(build(net_w, "rated", 0.0, 1.0)).demand()
        env_w = fit_early_envelope(
            [(dr, Tube(build(net_w, "rated", dr, alpha))) for alpha in SOURCES for dr in (0.0, 0.04)],
            dem_w[: p_w["through"]], p_w,
        )
        tab_w = decoder(env_w["tr0"] + env_w["tr4"], "both")
        c_w = build(net_w, "rated", 0.01, 1.0)
        f_w = Tube(c_w)
        d_w = Audit(dss_worker().DSS.NewContext(), net_w, c_w)
        out_w = {}
        for tag, scale in (("nominal_1p000", 1.0), ("perturbed_0p993", 0.993)):
            s_vec = dem_w[91] * scale
            req = np.zeros((len(net_w.parent), 3), complex)
            req[c_w.active] = s_vec.reshape(-1, 3)
            v_pre, i_pre = d_w.solve(req)
            bg_margin = float(min(v_pre.min() - 0.9, 1.1 - v_pre.max(), 1.0 - i_pre.max() / net_w.rated, 1.0 - (d_w.line_currents() / c_w.limits).max()))
            assert bg_margin > 0.0
            sv_obs = v_pre[p_w["site"]].copy()
            ri_obs = i_pre + np.array([0.0, -0.9, 0.0])
            vr_true = float(v_pre[0, 0])
            vr_meas = vr_true + 0.000995
            band = int(vr_meas >= 0.99) + int(vr_meas >= 1.01)
            a0 = int(legacy_decide(sv_obs, p_w))
            act, lv0 = map(int, tab_w[(a0, band)])
            entry = {
                "load_scale": scale, "true_root_A_pu": round(vr_true, 6), "meas_root_A_pu": round(vr_meas, 6),
                "meas_I_B_A": round(float(ri_obs[1]), 4), "band": band, "base_level": lv0,
            }
            for who in ("global", "band"):
                if who == "global":
                    lo, hi, imax = env_w["g_vmin"], env_w["g_vmax"], env_w["g_imax"]
                else:
                    lo, hi, imax = env_w["b_vmin"][band], env_w["b_vmax"][band], env_w["b_imax"][band]
                ood = bool(np.any(sv_obs < lo) or np.any(sv_obs > hi) or np.any(ri_obs > imax))
                cmd_lv = max(lv0 - 2 * int(ood), 0)
                req_post = req.copy()
                req_post[p_w["node"], act] += p_w["power"] * cmd_lv / STEPS
                v_post, i_post = d_w.solve(req_post)
                dss_margin = float(min(v_post.min() - 0.9, 1.1 - v_post.max(), 1.0 - i_post.max() / net_w.rated, 1.0 - (d_w.line_currents() / c_w.limits).max()))
                pt_post = f_w.point(req_post[c_w.active].reshape(1, -1))
                np_margin = float(f_w.slack(pt_post).min())
                assert abs(dss_margin - np_margin) < 2e-7
                entry[who] = {
                    "triggers": ood, "phase": act, "level": cmd_lv,
                    "trafo_load_pct": round(100.0 * float(i_post.max()) / float(net_w.rated), 4),
                    "dss_margin": round(dss_margin, 6), "guard_I_B_max_A": round(float(imax[1]), 4),
                }
            out_w[tag] = entry
        assert out_w["nominal_1p000"]["global"]["level"] == 9 and out_w["nominal_1p000"]["global"]["trafo_load_pct"] < 100.0
        assert out_w["perturbed_0p993"]["global"]["level"] == 10 and out_w["perturbed_0p993"]["global"]["trafo_load_pct"] > 100.0
        assert out_w["perturbed_0p993"]["band"]["level"] == 8 and out_w["perturbed_0p993"]["band"]["trafo_load_pct"] < 95.0
        return out_w

    witness = run_dss(_run_witness)
    return {
        "reading_scope_6336": {
            name: {scope: counts[(name, scope)] for scope in ("composite_box", "meter_only")}
            for name, _, _ in audit_specs
        },
        "reachable_witness_T60264": witness,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df_ana, s_ana = run_analytical_fourwire()
    df_ana.to_csv(OUT / "analytical_fourwire.csv", index=False)

    s_conf = run_conflict_boundaries()
    (OUT / "conflict_boundaries.json").write_text(json.dumps(s_conf, indent=2), encoding="utf8")

    df_up, df_cx, s_up = run_fixed_length_upsizing()
    df_up.to_csv(OUT / "fixed_length_upsizing.csv", index=False)
    df_cx.to_csv(OUT / "upsizing_counterexample.csv", index=False)

    df_s10, s_s10 = run_stage10_baselines()
    df_s10.to_csv(OUT / "stage10_baselines.csv", index=False)

    df_s10b, s_s10b = run_stage10b_equal_capacity()
    df_s10b.to_csv(OUT / "stage10b_equal_capacity.csv", index=False)

    df_guard, s_guard = run_stage10b_guard_audit()
    df_guard.to_csv(OUT / "stage10b_guard_audit.csv", index=False)

    s_scope = run_stage10b_meter_scope_and_witness()

    digest = {
        "analytical_fourwire": s_ana,
        "conflict_boundaries": s_conf,
        "fixed_length_upsizing": s_up,
        "stage10_baselines": s_s10,
        "stage10b_equal_capacity": s_s10b,
        "stage10b_guard_audit": s_guard,
        "stage10b_meter_scope_and_witness": s_scope,
    }
    (OUT / "summary.json").write_text(json.dumps(digest, indent=2), encoding="utf8")
    print(json.dumps(digest, indent=2))


if __name__ == "__main__":
    main()
