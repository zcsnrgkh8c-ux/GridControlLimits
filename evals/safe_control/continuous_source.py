"""Continuous upstream source-voltage interval [0.98, 1.02] pu Banach contraction study.

1. Off-grid stress test of the frozen 3-source (0.98/1.00/1.02 pu) 0.5-bit policy across
   6 intermediate source voltages (0.985, 0.990, 0.995, 1.005, 1.010, 1.015 pu; 16,224 centers),
   exposing 497 nominal endpoint violations (242 mixed + 255 drift, predominantly overvoltage).
2. Continuous-interval certification covering [0.98, 1.02] pu under fixed source magnitude
   during each one-shot ramp via 16 equal-width contraction slabs (delta_alpha = 0.00125 pu):
   - Reports equal-width slab-averaged capacity, worst common slab capacity, and per-template
     worst-slab capacity across budgets {0, 0.5, 2} bit.
   - Replays all 3 budgets across 13 dense & interior test voltages (35,152 centers each).
   - Benchmarks two 16-point dense discrete source-sampling controls (midpoints r=0, and
     endpoint-inclusive linspace r=0) at 0.5 bit, plus independent OpenDSS verification of
     a reachable perturbed transformer overload witness (Rural_T60297, head, h=141).
   - Evaluates continuous-slab 171-pair global threshold sensitivity and Eq. (9) site-max vs.
     coordinatewise legacy-phase relaxation counts.
   - Independently verifies ALL 497 previously violating cases (994 endpoint solves) in
     four-conductor OpenDSS (old frozen 3-source vs. new 16-slab 0.5-bit policy).
   - Audits the post-reading mid-ramp source-shift boundary witness (Rural_T150396, h=110)
     and feeder/location-pooled group-ID & legacy-phase side-information ablation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
import json
import math

import numpy as np
import pandas as pd

from gridlimits import Audit, E, Tube, dss_worker, read_data, run_dss
from gridlimits.physics import build
from gridlimits.ramp import ladder
from evals.fidelity.study import ROOT
from evals.predictability.data import decide
from evals.predictability.outcomes import actions
from evals.safe_control.build import EPS, OUT as STAGE10_OUT, RHO, STEPS, datasets, menu as orig_menu
from evals.safe_control.policy import decoder, frontier, score, unit, words

OUT = ROOT / "outputs" / "continuous_source"
MODES = ("update", "low", "high", "both")
CUTS = dict(zip(MODES, ([], [0.99], [1.01], [0.99, 1.01])))
OFFGRID_ALPHAS = (0.985, 0.990, 0.995, 1.005, 1.010, 1.015)
DENSE_ALPHAS = (0.980, 0.9837, 0.985, 0.990, 0.995, 0.9963, 1.000, 1.005, 1.0073, 1.010, 1.0137, 1.015, 1.020)
N_SLABS = 16


def _load_stage10(name: str):
    return json.loads((STAGE10_OUT / f"{name}.json").read_bytes())


def _group_key(r: dict) -> tuple[str, str, str, int]:
    return (r["kind"], r["net"], r["style"], int(r["group"]))


def _actions_coord(y: np.ndarray, p: dict, eps_vec: np.ndarray) -> set[int]:
    """Coordinatewise (per-phase radius) legacy-phase action set for Eq. (9) relaxation audit."""
    b = p["default"]
    tr = np.asarray(p["triggers"])
    if not len(tr):
        return {b}
    lo, hi = y - eps_vec, y + eps_vec
    left, right = np.maximum(lo, tr[:, :3] - tr[:, 3:]), np.minimum(hi, tr[:, :3] + tr[:, 3:])
    live = (left <= right).all(1)
    if not live.any():
        return {b}
    left, right = left[live], right[live]
    out = {1 - b}
    if ((left == lo).all(1) & (right == hi).all(1)).any():
        return out
    grid = []
    for j in range(3):
        cuts = np.unique(np.r_[lo[j], left[:, j], right[:, j], hi[j]])
        grid.append((cuts[1:] + cuts[:-1]) / 2)
    for q in product(*grid):
        if decide(np.asarray(q), p) == b:
            out.add(b)
            break
    return out


def _score_custom_cuts(rows: list[dict], cuts: list[float]) -> dict:
    def _band(x: float) -> int:
        return sum(x >= c for c in cuts)

    minima: dict[tuple[int, int], np.ndarray] = {}
    for r in rows:
        ws = [(a, k) for a in r["base"] for k in range(_band(r["lo"]), _band(r["hi"]) + 1)]
        for w in ws:
            minima[w] = np.minimum(minima.get(w, [STEPS, STEPS]), r["levels"])
    plan = {}
    for w, v in minima.items():
        old = w[0]
        plan[w] = (old, int(v[old])) if (v[old] == STEPS or v[old] >= v[1 - old]) else (1 - old, int(v[1 - old]))
    served = req = 0
    for r in rows:
        ws = [(a, k) for a in r["base"] for k in range(_band(r["lo"]), _band(r["hi"]) + 1)]
        lv = min(plan[w][1] for w in ws)
        served += lv * unit(r["W"])
        req += STEPS * unit(r["W"])
    return dict(bits=len(cuts) * len(rows), served_mW=served, request_mW=req, n=len(rows))


def _solve_all_budgets(
    slab_groups: dict, gkeys: list, budgets: tuple[float, ...] = (0.0, 0.5, 2.0)
) -> tuple[list[tuple[int, int, tuple[int, ...]]], dict[float, tuple[dict, dict, float, float]], int, int]:
    """Compute exact DP frontier once (scaling bit counts by gcd for speed) and extract policies."""
    menus = [[score(slab_groups[k], m, decoder(slab_groups[k], m)) for m in MODES] for k in gkeys]
    n_tot = sum(m[0]["n"] for m in menus)
    req_tot = sum(m[0]["request_mW"] for m in menus)
    g = math.gcd(*(m[1]["bits"] for m in menus))
    scaled_menus = [
        [dict(item, bits=item["bits"] // g) for item in slate]
        for slate in menus
    ]
    front = [(b * g, z_mw, ids) for b, z_mw, ids in frontier(scaled_menus)]
    out: dict[float, tuple[dict, dict, float, float]] = {}
    for br in budgets:
        best = max((pt for pt in front if pt[0] <= n_tot * br + 1e-9), key=lambda pt: pt[1])
        alloc, dec = {}, {}
        for k, midx in zip(gkeys, best[2], strict=True):
            m = MODES[midx]
            alloc[k] = m
            dec[k] = decoder(slab_groups[k], m)
        out[br] = (alloc, dec, best[0] / n_tot, 100.0 * best[1] / req_tot)
    return front, out, n_tot, req_tot


def _build_source_library(
    ds_list: list, alphas: np.ndarray, source_radius: float
) -> tuple[dict[tuple, list[dict]], dict[str, int]]:
    groups = defaultdict(list)
    coord_diff = {"mixed": 0, "drift": 0}
    for net, p, kind, dr, s, gs, sub in ds_list:
        for slab_idx, alpha in enumerate(alphas):
            f = Tube(build(net, "rated", dr, float(alpha)))
            pt = f.point(s)
            y = abs(pt.v.reshape(len(s), -1, 3)) / E
            _, _, dv0, _ = f.enclose(pt, pt, abs(s) * RHO, source_radius=source_radius)
            pre, levels = ladder(f, s, p["node"], p["power"], steps=STEPS, rho=RHO, source_radius=source_radius)
            dy = dv0.reshape(len(s), -1, 3) / E + EPS
            for i in range(len(s)):
                a = p["site"]
                poss_max = sorted(actions(y[i, a], p, dy[i, a].max()))
                if source_radius > 0 or float(alpha) in (0.98, 1.00, 1.02):
                    poss_coord = sorted(_actions_coord(y[i, a], p, dy[i, a]))
                    if poss_max != poss_coord:
                        coord_diff[kind] += 1
                z = float(y[i, 0, 0])
                rad = float(dy[i, 0, 0])
                groups[(kind, net.label, p["style"], int(gs[i]))].append(dict(
                    levels=levels[i].tolist(), pre_cert=bool(pre[i]), pre_ok=bool(pre[i]),
                    static_ok=True, base=poss_max, root_pu=z,
                    lo=z - rad, hi=z + rad, W=p["power"],
                    slab=slab_idx, tpl=(kind, net.label, p["style"], int(gs[i]), int(sub[i]), dr),
                ))
    return groups, coord_diff


def _replay_policy_on_dense(
    ds_list: list, dense_menus: dict, alloc_by_kind: dict, dec_by_kind: dict, record_offgrid: bool = False
) -> tuple[dict[str, dict], dict, list[dict]]:
    stats = {
        k: dict(
            n=0, positive=0, refused=0, bg_infeasible=0,
            uncert_pm1=0, nominal_over_cert=0, endpoint_viol=0,
            cert_served_mW=0, req_mW=0,
        )
        for k in ("mixed", "drift")
    }
    offgrid_cmds = {}
    uncert_cases = []

    for ds_idx, (net, p, kind, dr, s, gs, sub) in enumerate(ds_list):
        req_w_unit = unit(p["power"])
        alloc = alloc_by_kind[kind]
        dec = dec_by_kind[kind]
        st = stats[kind]
        for alpha in DENSE_ALPHAS:
            tmp = dense_menus[(ds_idx, alpha)]
            pos_cmds = []
            for j, (rec, g) in enumerate(zip(tmp, gs, strict=True)):
                gk = (kind, net.label, p["style"], int(g))
                m = alloc[gk]
                plan = dec[gk]
                ws = words(rec, m)
                choices = [plan.get(w, (w[0], 0)) for w in ws]
                uncert = any(lv > rec["levels"][a] for a, lv in choices)
                worst_lv = min(lv for _, lv in choices)
                mw = (rec["nominal"], sum(rec["root_pu"] >= c for c in CUTS[m]))
                a, lv = plan.get(mw, (mw[0], 0))
                st["n"] += 1
                st["cert_served_mW"] += worst_lv * req_w_unit
                st["req_mW"] += STEPS * req_w_unit
                st["uncert_pm1"] += int(uncert)
                if uncert:
                    uncert_cases.append((kind, net.label, p["style"], int(g), int(sub[j]), dr, alpha, m, choices))
                if not rec["pre_ok"]:
                    st["bg_infeasible"] += 1
                if lv > 0:
                    st["positive"] += 1
                    if lv > rec["levels"][a]:
                        st["nominal_over_cert"] += 1
                    pos_cmds.append((j, a, lv))
                else:
                    st["refused"] += 1
                if record_offgrid and alpha in OFFGRID_ALPHAS:
                    offgrid_cmds[(kind, net.label, p["style"], int(g), int(sub[j]), dr, alpha)] = (a, lv)

            if any(lv > tmp[j]["levels"][a] for j, a, lv in pos_cmds):
                f = Tube(build(net, "rated", dr, alpha))
                for a0 in (0, 1):
                    batch = [q for q in pos_cmds if q[1] == a0]
                    if not batch:
                        continue
                    ii = [q[0] for q in batch]
                    step = np.array([q[2] for q in batch])
                    pt = f.injection(s[ii], f.index(p["node"], a0), p["power"] * step / STEPS)
                    ok, bad, *_ = f.enclose(pt, pt, np.zeros_like(s[ii].real))
                    assert np.all(ok | bad)
                    st["endpoint_viol"] += int(bad.sum())
    return stats, offgrid_cmds, uncert_cases


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ds_list = list(datasets())

    # 1) Precompute 13-voltage replay menus ONCE (includes all 6 OFFGRID_ALPHAS + 3 discrete alphas)
    dense_menus: dict[tuple[int, float], list[dict]] = {}
    disc_coord_diff = {"mixed": 0, "drift": 0}
    for ds_idx, (net, p, kind, dr, s, gs, sub) in enumerate(ds_list):
        for alpha in DENSE_ALPHAS:
            f = Tube(build(net, "rated", dr, alpha))
            dense_menus[(ds_idx, alpha)] = orig_menu(f, s, p)
            if alpha in (0.98, 1.00, 1.02):
                pt = f.point(s)
                y = abs(pt.v.reshape(len(s), -1, 3)) / E
                _, _, dv0, _ = f.enclose(pt, pt, abs(s) * RHO)
                dy = dv0.reshape(len(s), -1, 3) / E + EPS
                for i in range(len(s)):
                    a = p["site"]
                    if sorted(actions(y[i, a], p, dy[i, a].max())) != sorted(_actions_coord(y[i, a], p, dy[i, a])):
                        disc_coord_diff[kind] += 1

    # 2) Frozen 3-source 0.5-bit off-grid stress test (reusing dense_menus at OFFGRID_ALPHAS)
    frozen = {
        (_group_key(z), z["mode"]): {(a, b): (c, d) for a, b, c, d in z["mapping"]}
        for z in _load_stage10("decoders")
    }
    allocated = {}
    for kind, budget in (("mixed", 888), ("drift", 3168)):
        ids = next(a["ids"] for a in _load_stage10("allocations") if a["kind"] == kind and a["bits"] == budget)
        for g, idx in zip(_load_stage10(f"{kind}_order"), ids, strict=True):
            allocated[tuple(g)] = MODES[int(idx)]

    off_stats: dict[tuple[str, float], Counter] = defaultdict(Counter)
    viol_cases: list[dict] = []
    for ds_idx, (net, p, kind, dr, s, gs, sub) in enumerate(ds_list):
        for alpha in OFFGRID_ALPHAS:
            tmp = dense_menus[(ds_idx, alpha)]
            cmds = []
            for j, (rec, g) in enumerate(zip(tmp, gs, strict=True)):
                gk = (kind, net.label, p["style"], int(g))
                mode = allocated[gk]
                plan = frozen[(gk, mode)]
                ws = words(rec, mode)
                choices = [plan.get(w, (w[0], 0)) for w in ws]
                uncert = any(lv > rec["levels"][a] for a, lv in choices)
                mw = (rec["nominal"], sum(rec["root_pu"] >= c for c in CUTS[mode]))
                a, lv = plan.get(mw, (mw[0], 0))
                st = off_stats[(kind, alpha)]
                st["n"] += 1
                st["uncert"] += int(uncert)
                if rec["pre_ok"] and lv > 0:
                    cmds.append((j, a, lv, mode, gk, int(sub[j]), float(rec["root_pu"])))

            f = Tube(build(net, "rated", dr, alpha))
            for a0 in (0, 1):
                batch = [q for q in cmds if q[1] == a0]
                if not batch:
                    continue
                ii = [q[0] for q in batch]
                step = np.array([q[2] for q in batch])
                pt = f.injection(s[ii], f.index(p["node"], a0), p["power"] * step / STEPS)
                ok, bad, *_ = f.enclose(pt, pt, np.zeros_like(s[ii].real))
                assert np.all(ok | bad)
                slacks = f.slack(pt)
                for idx_local in np.where(bad)[0]:
                    j, a, lv, mode, gk, sub_i, root_pu = batch[idx_local]
                    sl = slacks[idx_local]
                    cause = ("undervoltage", "overvoltage", "transformer", "line")[int(np.argmin(sl))]
                    off_stats[(kind, alpha)]["nominal_viol"] += 1
                    off_stats[(kind, alpha)][f"cause_{cause}"] += 1
                    viol_cases.append({
                        "kind": kind, "net": net.label, "style": p["style"],
                        "group": gk[3], "sub": sub_i, "dr": dr, "alpha": alpha,
                        "node": p["node"], "power": p["power"], "mode": mode,
                        "root_pu": root_pu, "frozen_phase": a, "frozen_lvl": lv,
                        "cause": cause, "min_margin": float(sl.min()),
                    })

    df_off = pd.DataFrame([
        {
            "alpha": alpha,
            "mixed_n": off_stats[("mixed", alpha)]["n"],
            "mixed_uncert": off_stats[("mixed", alpha)]["uncert"],
            "mixed_viol": off_stats[("mixed", alpha)]["nominal_viol"],
            "drift_n": off_stats[("drift", alpha)]["n"],
            "drift_uncert": off_stats[("drift", alpha)]["uncert"],
            "drift_viol": off_stats[("drift", alpha)]["nominal_viol"],
        }
        for alpha in OFFGRID_ALPHAS
    ])
    df_off.to_csv(OUT / "offgrid_by_voltage.csv", index=False)
    top2 = Counter(v["net"] for v in viol_cases).most_common(2)
    s_off = {
        "total_centers": int(df_off["mixed_n"].sum() + df_off["drift_n"].sum()),
        "mixed_uncert": int(df_off["mixed_uncert"].sum()),
        "mixed_viol": int(df_off["mixed_viol"].sum()),
        "drift_uncert": int(df_off["drift_uncert"].sum()),
        "drift_viol": int(df_off["drift_viol"].sum()),
        "total_viol": len(viol_cases),
        "causes": dict(Counter(v["cause"] for v in viol_cases)),
        "by_mode": dict(Counter(v["mode"] for v in viol_cases)),
        "top2_feeders": top2,
        "top2_share": sum(c for _, c in top2),
    }

    # 3) 16-slab continuous [0.98, 1.02] pu design + quantifiers + side-info + threshold sensitivity
    edges = np.linspace(0.98, 1.02, N_SLABS + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    delta = float(0.5 * (edges[1] - edges[0]))
    slab_groups, cont_coord_diff = _build_source_library(ds_list, mids, source_radius=delta)

    budgets = (0.0, 0.5, 2.0)
    policies: dict[tuple[str, float], tuple[dict, dict]] = {}
    front_rows, quant_rows = [], []
    cap_summary = {}

    for kind in ("mixed", "drift"):
        gkeys = sorted(k for k in slab_groups if k[0] == kind)
        front, by_br, n_tot, req_tot = _solve_all_budgets(slab_groups, gkeys, budgets)
        for b, z_mw, _ in front:
            front_rows.append({"kind": kind, "bits": b, "bits_per_request": b / n_tot, "capacity_pct": 100.0 * z_mw / req_tot})
        kind_caps = {"n_slab_centers": n_tot}
        for br in budgets:
            alloc, dec, actual_b, avg_pct = by_br[br]
            policies[(kind, br)] = (alloc, dec)
            slab_served = np.zeros(N_SLABS, dtype=np.int64)
            slab_req = np.zeros(N_SLABS, dtype=np.int64)
            tpl_min, tpl_req = {}, {}
            for k in gkeys:
                m, plan = alloc[k], dec[k]
                for r in slab_groups[k]:
                    lv = min(plan.get(w, (w[0], 0))[1] for w in words(r, m))
                    srv, rq = lv * unit(r["W"]), STEPS * unit(r["W"])
                    slab_served[r["slab"]] += srv
                    slab_req[r["slab"]] += rq
                    tk = r["tpl"]
                    tpl_min[tk] = min(tpl_min.get(tk, srv), srv)
                    tpl_req[tk] = rq
            slab_pcts = 100.0 * slab_served / slab_req
            worst_common = float(slab_pcts.min())
            tpl_worst = 100.0 * sum(tpl_min.values()) / sum(tpl_req.values())
            quant_rows.append({
                "kind": kind, "budget": br, "actual_bits": round(actual_b, 6), "n_slab_centers": n_tot,
                "slab_avg_pct": round(avg_pct, 4), "worst_common_slab_pct": round(worst_common, 4),
                "best_common_slab_pct": round(float(slab_pcts.max()), 4), "per_template_worst_pct": round(tpl_worst, 4),
            })
            btag = "0b" if br == 0.0 else ("0p5b" if br == 0.5 else "2b")
            kind_caps[f"cap_{btag}_pct"] = round(avg_pct, 4)
            kind_caps[f"actual_bits_{btag}"] = round(actual_b, 6)
            kind_caps[f"worst_common_{btag}_pct"] = round(worst_common, 4)
            kind_caps[f"per_template_worst_{btag}_pct"] = round(tpl_worst, 4)
        c0, c05, c2 = kind_caps["cap_0b_pct"], kind_caps["cap_0p5b_pct"], kind_caps["cap_2b_pct"]
        kind_caps["comm_gain_frac_0p5b_pct"] = round(100.0 * (c05 - c0) / (c2 - c0), 2)
        cap_summary[kind] = kind_caps

    # Per-feeder 16-slab capacity breakdown (12 mixed + 16 drift = 28 feeders) & off-grid concentration
    off_by_feeder_n = Counter()
    off_by_feeder_v = Counter()
    for _, _, kind, _, s, _, _ in ds_list:
        pass
    for ds_idx, (net, p, kind, dr, s, gs, sub) in enumerate(ds_list):
        off_by_feeder_n[(kind, net.label)] += len(s) * len(OFFGRID_ALPHAS)
    for vc in viol_cases:
        off_by_feeder_v[(vc["kind"], vc["net"])] += 1

    feeder_rows = []
    per_feeder_summary = {}
    for kind in ("mixed", "drift"):
        gkeys = sorted(k for k in slab_groups if k[0] == kind)
        a0_map, d0_map = policies[(kind, 0.0)]
        a5_map, d5_map = policies[(kind, 0.5)]
        by_net = defaultdict(list)
        for k in gkeys:
            by_net[k[1]].append(k)
        tot_req_kind = sum(STEPS * unit(r["W"]) for k in gkeys for r in slab_groups[k])
        caps_05 = []
        n_gained = 0
        n_below90 = 0
        for net_label, net_gkeys in sorted(by_net.items()):
            s0 = s5 = req_f = bits_f = ref_f = n_c = 0
            for k in net_gkeys:
                m0, p0 = a0_map[k], d0_map[k]
                m5, p5 = a5_map[k], d5_map[k]
                b_cost = len(CUTS[m5])
                for r in slab_groups[k]:
                    n_c += 1
                    rq = STEPS * unit(r["W"])
                    req_f += rq
                    lv0 = min(p0.get(w, (w[0], 0))[1] for w in words(r, m0))
                    lv5 = min(p5.get(w, (w[0], 0))[1] for w in words(r, m5))
                    s0 += lv0 * unit(r["W"])
                    s5 += lv5 * unit(r["W"])
                    bits_f += b_cost
                    if lv5 == 0:
                        ref_f += 1
            p0_pct = 100.0 * s0 / req_f
            p5_pct = 100.0 * s5 / req_f
            gain_pp = p5_pct - p0_pct
            caps_05.append(p5_pct)
            if gain_pp > 1e-9:
                n_gained += 1
            if p5_pct < 90.0:
                n_below90 += 1
            feeder_rows.append({
                "kind": kind, "net": net_label, "n_groups": len(net_gkeys),
                "n_slab_centers": n_c, "req_share_pct": round(100.0 * req_f / tot_req_kind, 4),
                "cap_0b_pct": round(p0_pct, 4), "cap_0p5b_pct": round(p5_pct, 4),
                "gain_over_0b_pp": round(gain_pp, 4), "actual_bits_0p5b": round(bits_f / n_c, 6),
                "refused_centers_0p5b": ref_f,
                "offgrid_centers": off_by_feeder_n[(kind, net_label)],
                "offgrid_viol": off_by_feeder_v[(kind, net_label)],
            })
        per_feeder_summary[kind] = {
            "n_feeders": len(by_net),
            "median_cap_0p5b_pct": round(float(np.median(caps_05)), 4),
            "min_cap_0p5b_pct": round(float(min(caps_05)), 4),
            "max_cap_0p5b_pct": round(float(max(caps_05)), 4),
            "n_below_90pct": n_below90,
            "n_gained_over_0b": n_gained,
        }
    df_feeder = pd.DataFrame(feeder_rows).sort_values(["kind", "cap_0p5b_pct", "net"]).reset_index(drop=True)
    top2_off_centers = sum(off_by_feeder_n[(k_t, n_t)] for n_t, _ in top2 for k_t in ("mixed", "drift") if off_by_feeder_n[(k_t, n_t)])
    per_feeder_summary["total_feeders_gained_over_0b"] = per_feeder_summary["mixed"]["n_gained_over_0b"] + per_feeder_summary["drift"]["n_gained_over_0b"]
    per_feeder_summary["top2_offgrid_center_share_pct"] = round(100.0 * top2_off_centers / s_off["total_centers"], 2)
    per_feeder_summary["top2_offgrid_viol_share_pct"] = round(100.0 * s_off["top2_share"] / s_off["total_viol"], 2)

    # Side-information pooling ablation
    side_rows = []
    for kind in ("mixed", "drift"):
        for grouping in ("original", "feeder_style"):
            for keep_legacy in (True, False):
                grouped = defaultdict(list)
                for gk, recs in slab_groups.items():
                    if gk[0] != kind:
                        continue
                    new_k = gk if grouping == "original" else (gk[0], gk[1], gk[2], 0)
                    for r in recs:
                        grouped[new_k].append(r if keep_legacy else dict(r, base=[0]))
                gkeys_p = sorted(grouped)
                _, by_br_p, _, _ = _solve_all_budgets(grouped, gkeys_p, budgets)
                side_rows.append({
                    "kind": kind, "grouping": grouping, "legacy_phase": int(keep_legacy),
                    "n_groups": len(gkeys_p), "cap_0b_pct": round(by_br_p[0.0][3], 4),
                    "cap_0p5b_pct": round(by_br_p[0.5][3], 4), "actual_bits_0p5": round(by_br_p[0.5][2], 6),
                    "cap_2b_pct": round(by_br_p[2.0][3], 4),
                })
    df_side = pd.DataFrame(side_rows)

    # Continuous-slab 171-pair global threshold sensitivity at 0.5 bit & 2 bit
    grid_pts = [round(0.980 + 0.0025 * k, 4) for k in range(19)]
    thresh_rows = []
    for kind in ("mixed", "drift"):
        gkeys = sorted(k for k in slab_groups if k[0] == kind)
        n_tot = sum(len(slab_groups[k]) for k in gkeys)
        req_tot = sum(STEPS * unit(r["W"]) for k in gkeys for r in slab_groups[k])
        g_div = math.gcd(*(len(slab_groups[k]) for k in gkeys))
        c0_slates = {k: _score_custom_cuts(slab_groups[k], []) for k in gkeys}
        c1_cache = {
            c: {k: _score_custom_cuts(slab_groups[k], [c]) for k in gkeys}
            for c in grid_pts
        }
        best_05 = (0.0, (0.99, 1.01))
        best_2 = (0.0, (0.99, 1.01))
        for i1, c1 in enumerate(grid_pts):
            for c2_cut in grid_pts[i1 + 1:]:
                menus_c = []
                for k in gkeys:
                    s0 = c0_slates[k]
                    s1 = c1_cache[c1][k]
                    s2 = c1_cache[c2_cut][k]
                    s3 = _score_custom_cuts(slab_groups[k], [c1, c2_cut])
                    menus_c.append([dict(item, bits=item["bits"] // g_div) for item in (s0, s1, s2, s3)])
                front_c = [(b * g_div, z_mw) for b, z_mw, _ in frontier(menus_c)]
                p05 = 100.0 * max(z for b, z in front_c if b <= n_tot * 0.5 + 1e-9) / req_tot
                p2 = 100.0 * max(z for _, z in front_c) / req_tot
                if p05 > best_05[0]:
                    best_05 = (p05, (c1, c2_cut))
                if p2 > best_2[0]:
                    best_2 = (p2, (c1, c2_cut))
        ref_05, ref_2 = cap_summary[kind]["cap_0p5b_pct"], cap_summary[kind]["cap_2b_pct"]
        thresh_rows.append({
            "kind": kind, "budget": 0.5, "ref_pct": ref_05, "best_lo": best_05[1][0],
            "best_hi": best_05[1][1], "best_pct": round(best_05[0], 4), "gain_pp": round(best_05[0] - ref_05, 4),
        })
        thresh_rows.append({
            "kind": kind, "budget": 2.0, "ref_pct": ref_2, "best_lo": best_2[1][0],
            "best_hi": best_2[1][1], "best_pct": round(best_2[0], 4), "gain_pp": round(best_2[0] - ref_2, 4),
        })
    df_thresh = pd.DataFrame(thresh_rows)

    # 4) Replay all 3 budgets of continuous 16-slab policy on 13 test voltages
    rep_rows = []
    cont_cmds_05 = {}
    for br in budgets:
        st_map, cmds_off, _ = _replay_policy_on_dense(
            ds_list, dense_menus,
            {"mixed": policies[("mixed", br)][0], "drift": policies[("drift", br)][0]},
            {"mixed": policies[("mixed", br)][1], "drift": policies[("drift", br)][1]},
            record_offgrid=(br == 0.5),
        )
        if br == 0.5:
            cont_cmds_05 = cmds_off
        for kind in ("mixed", "drift"):
            st = st_map[kind]
            rep_rows.append({
                "kind": kind, "budget": br, "centers": st["n"],
                "replay_certified_pct": round(100.0 * st["cert_served_mW"] / st["req_mW"], 4),
                "positive": st["positive"], "refused": st["refused"],
                "bg_infeasible": st["bg_infeasible"], "uncert_pm1": st["uncert_pm1"],
                "nominal_over_cert": st["nominal_over_cert"], "endpoint_viol": st["endpoint_viol"],
            })
    df_replay = pd.DataFrame(rep_rows)

    # 5) Dense discrete source-sampling controls at 0.5 bit (16 midpoints r=0 & 16 incl. endpoints r=0)
    ablation_rows = []
    endgrid_alloc, endgrid_dec = {}, {}
    for label, alphas_ctrl in (
        ("16_midpoints_r0", mids),
        ("16_endgrid_r0", np.linspace(0.98, 1.02, N_SLABS)),
    ):
        ctrl_groups, _ = _build_source_library(ds_list, alphas_ctrl, source_radius=0.0)
        alloc_k, dec_k = {}, {}
        for kind in ("mixed", "drift"):
            gkeys = sorted(k for k in ctrl_groups if k[0] == kind)
            _, by_br_c, _, _ = _solve_all_budgets(ctrl_groups, gkeys, (0.5,))
            alloc_k[kind], dec_k[kind] = by_br_c[0.5][0], by_br_c[0.5][1]
        if label == "16_endgrid_r0":
            endgrid_alloc, endgrid_dec = alloc_k, dec_k
        st_c, _, _ = _replay_policy_on_dense(ds_list, dense_menus, alloc_k, dec_k, record_offgrid=False)
        ablation_rows.append({
            "source_design": label, "budget": 0.5,
            "mixed_cmd_pct": round(100.0 * st_c["mixed"]["cert_served_mW"] / st_c["mixed"]["req_mW"], 4),
            "drift_cmd_pct": round(100.0 * st_c["drift"]["cert_served_mW"] / st_c["drift"]["req_mW"], 4),
            "uncert_pm1_total": st_c["mixed"]["uncert_pm1"] + st_c["drift"]["uncert_pm1"],
            "nominal_viol_total": st_c["mixed"]["endpoint_viol"] + st_c["drift"]["endpoint_viol"],
            "refused_total": st_c["mixed"]["refused"] + st_c["drift"]["refused"],
        })
    # Append continuous 16-slab 0.5-bit row for clean side-by-side table
    r_m05 = next(r for r in rep_rows if r["kind"] == "mixed" and r["budget"] == 0.5)
    r_d05 = next(r for r in rep_rows if r["kind"] == "drift" and r["budget"] == 0.5)
    ablation_rows.append({
        "source_design": "16_continuous_slabs", "budget": 0.5,
        "mixed_cmd_pct": r_m05["replay_certified_pct"], "drift_cmd_pct": r_d05["replay_certified_pct"],
        "uncert_pm1_total": r_m05["uncert_pm1"] + r_d05["uncert_pm1"],
        "nominal_viol_total": r_m05["endpoint_viol"] + r_d05["endpoint_viol"],
        "refused_total": r_m05["refused"] + r_d05["refused"],
    })
    df_ablation = pd.DataFrame(ablation_rows)

    # 6) Exhaustive 497/497 paired four-conductor OpenDSS audit + endgrid perturbed OpenDSS witness
    net_map = {n.label: n for area in ("Rural", "Urban") for n in read_data(area)[0]}
    s_lookup = {
        (kind, net.label, p["style"], int(gs[j]), int(sub[j]), dr): (s[j], p)
        for net, p, kind, dr, s, gs, sub in ds_list for j in range(len(s))
    }

    grouped_viols = defaultdict(list)
    for vc in viol_cases:
        ck = (vc["kind"], vc["net"], vc["style"], vc["group"], vc["sub"], vc["dr"], vc["alpha"])
        ca, clv = cont_cmds_05[ck]
        grouped_viols[(vc["net"], vc["dr"], vc["alpha"])].append({**vc, "cont_phase": ca, "cont_lvl": clv})

    # Lookup Rural_T60297 head group=121 sub=141 dr=0.03 alpha=0.99 for endgrid perturbed OpenDSS witness
    eg_key = ("drift", "Rural_T60297", "head", 121, 141, 0.03)
    eg_gk = ("drift", "Rural_T60297", "head", 121)
    eg_s, eg_p = s_lookup[eg_key]
    eg_mode_disc = endgrid_alloc["drift"][eg_gk]
    eg_plan_disc = endgrid_dec["drift"][eg_gk]
    eg_mode_slab = policies[("drift", 0.5)][0][eg_gk]
    eg_plan_slab = policies[("drift", 0.5)][1][eg_gk]

    def _run_dss_all():
        ctx = dss_worker().DSS.NewContext()
        dss_rows = []
        for (net_label, dr, alpha), items in sorted(grouped_viols.items()):
            n = net_map[net_label]
            c = build(n, "rated", dr, alpha)
            f = Tube(c)
            d = Audit(ctx, n, c)
            ids = np.flatnonzero(c.net.length_km)
            for item in items:
                s_vec, _ = s_lookup[(item["kind"], item["net"], item["style"], item["group"], item["sub"], item["dr"])]
                pair_out = {
                    "kind": item["kind"], "net": item["net"], "style": item["style"],
                    "group": item["group"], "sub": item["sub"], "dr": item["dr"],
                    "alpha": item["alpha"], "power": item["power"], "mode": item["mode"],
                    "root_pu": item["root_pu"], "old_phase": item["frozen_phase"],
                    "old_level": item["frozen_lvl"], "new_phase": item["cont_phase"],
                    "new_level": item["cont_lvl"],
                }
                for prefix, ph, lv, expect_safe in (
                    ("old", item["frozen_phase"], item["frozen_lvl"], False),
                    ("new", item["cont_phase"], item["cont_lvl"], True),
                ):
                    req = np.zeros((len(n.parent), 3), complex)
                    req[c.active] = s_vec.reshape(-1, 3)
                    req[item["node"], ph] += item["power"] * lv / STEPS
                    pt = f.point(req[c.active].reshape(1, -1))
                    v, src_i = d.solve(req)
                    lines = d.line_currents()
                    thermal = 1.0 - (lines / c.limits).max() if c.limits is not None else 1.0
                    slack = float(min(v.min() - 0.9, 1.1 - v.max(), 1.0 - src_i.max() / c.net.rated, thermal))
                    dv = float(abs(v - abs(pt.v).reshape(-1, 3) / E).max())
                    di = float(max(
                        abs(src_i - abs(f.root(pt.i))).max(),
                        abs(lines[ids] - abs(c.currents(pt.i)[0, ids])).max(),
                    ))
                    assert dv < 1e-7 and di < 1e-4
                    if not expect_safe:
                        assert slack < 0.0
                    else:
                        assert lv > 0 and slack > 0.0
                    pair_out[f"{prefix}_max_v_pu"] = float(v.max())
                    pair_out[f"{prefix}_margin"] = slack
                    pair_out[f"{prefix}_err_pu"] = dv
                    pair_out[f"{prefix}_err_A"] = di
                dss_rows.append(pair_out)

        # OpenDSS witness for 16-point endpoint-inclusive discrete control under +0.9% load & +0.0008 pu meter error
        n_eg = net_map["Rural_T60297"]
        c_eg = build(n_eg, "rated", 0.03, 0.99)
        f_eg = Tube(c_eg)
        d_eg = Audit(ctx, n_eg, c_eg)
        s_pert = eg_s * 1.009
        pt_pre = f_eg.point(s_pert.reshape(1, -1))
        y_pre = abs(pt_pre.v.reshape(-1, 3)) / E
        a_old = decide(y_pre[eg_p["site"]], eg_p)
        v_root_true = float(y_pre[0, 0])
        v_root_meas = v_root_true + 0.0008
        w_disc = (a_old, sum(v_root_meas >= cut for cut in CUTS[eg_mode_disc]))
        w_slab = (a_old, sum(v_root_meas >= cut for cut in CUTS[eg_mode_slab]))
        ph_d, lv_d = eg_plan_disc[w_disc]
        ph_s, lv_s = eg_plan_slab[w_slab]

        eg_out = {
            "net": "Rural_T60297", "style": "head", "group": 121, "index": 141, "dr": 0.03, "alpha": 0.99,
            "load_scale": 1.009, "root_true_pu": round(v_root_true, 6), "root_meas_pu": round(v_root_meas, 6),
        }
        for tag, ph, lv in (("endgrid_disc", ph_d, lv_d), ("continuous_slab", ph_s, lv_s)):
            req = np.zeros((len(n_eg.parent), 3), complex)
            req[c_eg.active] = s_pert.reshape(-1, 3)
            req[eg_p["node"], ph] += eg_p["power"] * lv / STEPS
            v, src_i = d_eg.solve(req)
            trafo_pct = float(100.0 * src_i.max() / c_eg.net.rated)
            eg_out[tag] = {"phase": ph, "level": lv, "trafo_load_pct": round(trafo_pct, 4), "max_v_pu": round(float(v.max()), 6)}
        assert eg_out["endgrid_disc"]["trafo_load_pct"] > 100.0
        assert eg_out["continuous_slab"]["trafo_load_pct"] < 100.0
        return dss_rows, eg_out

    dss_rows, endgrid_witness = run_dss(_run_dss_all)
    df_dss = pd.DataFrame(dss_rows)
    assert len(df_dss) == 497

    # Post-reading mid-ramp source-shift boundary witness: Rural_T150396 remote hour 110 branch 1
    w_case = next(
        vc for vc in viol_cases
        if vc["net"] == "Rural_T150396" and vc["style"] == "remote" and vc["alpha"] == 1.010
        and vc["group"] == 110 and vc["sub"] == 1
    )
    w_key = (w_case["kind"], w_case["net"], w_case["style"], w_case["group"], w_case["sub"], w_case["dr"])
    w_s, _ = s_lookup[w_key]
    w_n = net_map[w_case["net"]]
    w_old_ph, w_old_lv = w_case["frozen_phase"], w_case["frozen_lvl"]
    w_new_ph, w_new_lv = cont_cmds_05[(*w_key, 1.010)]
    w_reread_ph, w_reread_lv = cont_cmds_05[(*w_key, 1.015)]

    def _peak_v(alpha_val: float, ph: int, lv: int) -> float:
        f_w = Tube(build(w_n, "rated", w_case["dr"], alpha_val))
        pt_w = f_w.injection(w_s.reshape(1, -1), f_w.index(w_case["node"], ph), w_case["power"] * lv / STEPS)
        return float(abs(pt_w.v).max() / E)

    source_shift_witness = {
        "net": w_case["net"], "style": w_case["style"], "group": w_case["group"], "sub": w_case["sub"],
        "mode_3src": w_case["mode"], "root_pu_at_1p010": round(w_case["root_pu"], 6),
        "fixed_old_1p010": {"phase": w_old_ph, "level": w_old_lv, "peak_v_pu": round(_peak_v(1.010, w_old_ph, w_old_lv), 6)},
        "fixed_new_1p010": {"phase": w_new_ph, "level": w_new_lv, "peak_v_pu": round(_peak_v(1.010, w_new_ph, w_new_lv), 6)},
        "shifted_new_1p010_to_1p015": {"phase": w_new_ph, "level": w_new_lv, "peak_v_pu": round(_peak_v(1.015, w_new_ph, w_new_lv), 6)},
        "reread_new_1p015": {"phase": w_reread_ph, "level": w_reread_lv, "peak_v_pu": round(_peak_v(1.015, w_reread_ph, w_reread_lv), 6)},
    }

    transitions = Counter(zip(df_dss["old_level"], df_dss["new_level"]))
    before_pct = float(100.0 * (df_dss["power"] * df_dss["old_level"] / STEPS).sum() / df_dss["power"].sum())
    after_pct = float(100.0 * (df_dss["power"] * df_dss["new_level"] / STEPS).sum() / df_dss["power"].sum())

    s_cont = {
        "n_slabs": N_SLABS,
        "delta_alpha_pu": delta,
        "capacities": cap_summary,
        "per_feeder_0p5b": per_feeder_summary,
        "dense_replay_3budgets": {
            f"{r['kind']}_{r['budget']}": {k: v for k, v in r.items() if k not in ("kind", "budget")}
            for r in rep_rows
        },
        "dense_sampling_ablation": ablation_rows,
        "endgrid_perturbed_witness": endgrid_witness,
        "threshold_sensitivity_171": thresh_rows,
        "eq9_site_max_vs_coord_diff": {"discrete_3src": disc_coord_diff, "continuous_16slab": cont_coord_diff},
        "side_information": {
            "pooled_mixed_0p5b_pct": float(df_side[(df_side.kind == "mixed") & (df_side.grouping == "feeder_style") & (df_side.legacy_phase == 1)]["cap_0p5b_pct"].iloc[0]),
            "pooled_drift_0p5b_pct": float(df_side[(df_side.kind == "drift") & (df_side.grouping == "feeder_style") & (df_side.legacy_phase == 1)]["cap_0p5b_pct"].iloc[0]),
            "legacy_phase_ablation_max_diff_pp": float(
                abs(df_side[df_side.legacy_phase == 1]["cap_0p5b_pct"].values - df_side[df_side.legacy_phase == 0]["cap_0p5b_pct"].values).max()
            ),
        },
        "opendss_paired_497": {
            "n_pairs": len(df_dss), "n_endpoint_solves": 2 * len(df_dss),
            "new_violations": 0, "new_refusals": int((df_dss["new_level"] == 0).sum()),
            "all_derated": int((df_dss["new_level"] < df_dss["old_level"]).sum()),
            "changed_phase": int((df_dss["new_phase"] != df_dss["old_phase"]).sum()),
            "level_transitions": {f"{a}->{b}": c for (a, b), c in sorted(transitions.items())},
            "old_retained_pct": round(before_pct, 4), "new_retained_pct": round(after_pct, 4),
            "new_min_margin": float(df_dss["new_margin"].min()),
            "max_err_pu": float(max(df_dss["old_err_pu"].max(), df_dss["new_err_pu"].max())),
            "max_err_A": float(max(df_dss["old_err_A"].max(), df_dss["new_err_A"].max())),
        },
        "source_shift_witness": source_shift_witness,
    }

    pd.DataFrame(front_rows).to_csv(OUT / "continuous_frontier.csv", index=False)
    pd.DataFrame(quant_rows).to_csv(OUT / "slab_quantifiers.csv", index=False)
    df_feeder.to_csv(OUT / "per_feeder_16slab.csv", index=False)
    df_replay.to_csv(OUT / "replay_3budgets.csv", index=False)
    df_ablation.to_csv(OUT / "dense_sampling_ablation.csv", index=False)
    df_thresh.to_csv(OUT / "threshold_sensitivity.csv", index=False)
    df_side.to_csv(OUT / "side_information.csv", index=False)
    df_dss.to_csv(OUT / "opendss_check.csv", index=False)

    digest = {"frozen_3src_offgrid": s_off, "continuous_16slab": s_cont}
    (OUT / "summary.json").write_text(json.dumps(digest, indent=2), encoding="utf8")
    print(json.dumps(digest, indent=2))


if __name__ == "__main__":
    main()
