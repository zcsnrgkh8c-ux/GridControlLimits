"""Stage 10b: Forensic diagnosis of the 142 cross-window expirations & zero-leakage online safety baselines."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gridlimits import Audit, E, Tube, dss_worker, read_data, run_dss
from gridlimits.physics import build
from gridlimits.ramp import ladder
from evals.fidelity.study import ROOT
from .build import EPS, OUT as STAGE10_OUT, SOURCES, STEPS, VALID, menu
from .policy import decoder, unit, words

OUT = ROOT / "outputs" / "online"
EVIDENCE = ROOT / "evidence"
V_ERR = EPS   # 0.001 pu
I_ERR = 1.0   # 1.0 A


def _band_range(v0: float) -> range:
    cuts = (0.99, 1.01)
    lo = sum((v0 - V_ERR) >= c for c in cuts)
    hi = sum((v0 + V_ERR) >= c for c in cuts)
    return range(lo, hi + 1)


def fit_early_envelope(f_list: list[Tube], demand_early: np.ndarray, plan: dict) -> dict:
    """Fit zero-leakage early-only decoder menus and (site_v, root_i) envelopes.

    Uses ONLY `demand_early` (`1..through`) and protocol tolerances (`V_ERR`, `I_ERR`).
    """
    tr0, tr4 = [], []
    esv, eri = [], []
    esv_b: dict[int, list[np.ndarray]] = defaultdict(list)
    eri_b: dict[int, list[np.ndarray]] = defaultdict(list)

    for dr, f in f_list:
        recs = menu(f, demand_early, plan)
        if dr == 0.0:
            tr0.extend(recs)
        else:
            tr4.extend(recs)
        pt = f.point(demand_early)
        v_pu = abs(pt.v.reshape(len(demand_early), -1, 3)) / E
        ri = abs(f.root(pt.i))
        sv = v_pu[:, plan["site"], :]
        rv0 = v_pu[:, 0, 0]
        esv.append(sv)
        eri.append(ri)
        for i in range(len(demand_early)):
            for b in _band_range(float(rv0[i])):
                esv_b[b].append(sv[i])
                eri_b[b].append(ri[i])

    esv_arr = np.vstack(esv)
    eri_arr = np.vstack(eri)
    return {
        "tr0": tr0,
        "tr4": tr4,
        "g_vmin": esv_arr.min(axis=0),
        "g_vmax": esv_arr.max(axis=0),
        "g_imax": eri_arr.max(axis=0),
        "b_vmin": {b: np.vstack(v).min(axis=0) for b, v in esv_b.items()},
        "b_vmax": {b: np.vstack(v).max(axis=0) for b, v in esv_b.items()},
        "b_imax": {b: np.vstack(v).max(axis=0) for b, v in eri_b.items()},
        "early_max_p": float(np.max(np.sum(demand_early.real, axis=1))),
    }


def evaluate_center_two_sided(
    r: dict,
    sv: np.ndarray,
    ri: np.ndarray,
    rated: float,
    ex_lvl: list[int],
    dec: dict,
    mode: str,
    env: dict,
    *,
    band_box: bool = False,
    use_v: bool = False,
    use_i: bool = False,
    backoff: int = 0,
    unif: int = 0,
    abstain_on_ood: bool = False,
    pre_limit: bool = False,
) -> dict:
    """Strictly evaluate one center under two-sided adversarial bounded meter noise.

    - Safety check uses INWARD noise (hardest to trigger OOD / pre-limit guard).
    - Capacity lower bound uses OUTWARD noise (easiest to trigger false-alarm backoff).
    """
    ws = words(r, mode)
    ab_g = pre_limit and bool(
        (sv.min() + V_ERR <= 0.90)
        or (sv.max() - V_ERR >= 1.10)
        or (ri.max() - I_ERR >= rated)
    )
    ab_p = pre_limit and bool(
        (sv.min() - V_ERR <= 0.90)
        or (sv.max() + V_ERR >= 1.10)
        or (ri.max() + I_ERR >= rated)
    )

    expired = False
    exact_viol = False
    min_cap_worst = STEPS
    min_cap_best = STEPS
    any_og = False
    any_op = False
    worst_safety_action = (ws[0][0], 0)
    max_over = -999

    for w in ws:
        b = w[1]
        if band_box and b in env["b_vmin"]:
            vlo, vhi, ihi = env["b_vmin"][b], env["b_vmax"][b], env["b_imax"][b]
        else:
            vlo, vhi, ihi = env["g_vmin"], env["g_vmax"], env["g_imax"]

        og = op = False
        if use_v:
            og |= bool(((sv + V_ERR) < vlo).any() or ((sv - V_ERR) > vhi).any())
            op |= bool(((sv - V_ERR) < vlo).any() or ((sv + V_ERR) > vhi).any())
        if use_i:
            og |= bool(((ri - I_ERR) > ihi).any())
            op |= bool(((ri + I_ERR) > ihi).any())
        any_og |= og
        any_op |= op

        ba, bl = dec.get(w, (w[0], 0))
        # Safety branch (adversarial inward noise)
        if ab_g:
            sa, sl = w[0], 0
        else:
            sa = ba
            sl = max(0, bl - unif)
            if og:
                sl = 0 if abstain_on_ood else max(0, sl - backoff)

        over = sl - r["levels"][sa]
        if over > max_over:
            max_over = over
            worst_safety_action = (sa, sl)
        if sl > r["levels"][sa]:
            expired = True
            if sl > ex_lvl[sa]:
                exact_viol = True

        # Worst-case capacity branch (adversarial outward noise)
        if ab_p:
            cl_worst = 0
        else:
            cl_worst = max(0, bl - unif)
            if op:
                cl_worst = 0 if abstain_on_ood else max(0, cl_worst - backoff)
        min_cap_worst = min(min_cap_worst, cl_worst)
        min_cap_best = min(min_cap_best, sl)

    u_mw = unit(r["W"])
    return {
        "expired": expired,
        "exact_viol": exact_viol,
        "served_worst_mW": min_cap_worst * u_mw,
        "served_best_mW": min_cap_best * u_mw,
        "request_mW": STEPS * u_mw,
        "refused_worst": min_cap_worst == 0,
        "ood_g": any_og,
        "ood_p": any_op,
        "safety_action": worst_safety_action,
        "max_over": max_over,
    }


STRATEGIES = [
    ("frozen_update_0b", "update", dict(use_dr04=False)),
    ("frozen_both_2b", "both", dict(use_dr04=False)),
    ("hardened_dr04", "both", dict(use_dr04=True)),
    ("uniform_backoff_1", "both", dict(use_dr04=True, unif=1)),
    ("uniform_backoff_2", "both", dict(use_dr04=True, unif=2)),
    ("band_ood_v_1", "both", dict(use_dr04=True, band_box=True, use_v=True, backoff=1, pre_limit=True)),
    ("band_ood_i_1", "both", dict(use_dr04=True, band_box=True, use_i=True, backoff=1, pre_limit=True)),
    ("band_ood_i_2", "both", dict(use_dr04=True, band_box=True, use_i=True, backoff=2, pre_limit=True)),
    ("global_ood_vi_1", "both", dict(use_dr04=True, band_box=False, use_v=True, use_i=True, backoff=1, pre_limit=True)),
    ("global_ood_vi_2", "both", dict(use_dr04=True, band_box=False, use_v=True, use_i=True, backoff=2, pre_limit=True)),
    ("band_ood_vi_1", "both", dict(use_dr04=True, band_box=True, use_v=True, use_i=True, backoff=1, pre_limit=True)),
    ("band_ood_vi_2", "both", dict(use_dr04=True, band_box=True, use_v=True, use_i=True, backoff=2, pre_limit=True)),
    ("band_ood_vi_abstain", "both", dict(use_dr04=True, band_box=True, use_v=True, use_i=True, abstain_on_ood=True, pre_limit=True)),
    ("causal_roll_band_vi_2", "both", dict(use_dr04=True, band_box=True, use_v=True, use_i=True, backoff=2, pre_limit=True, causal=True)),
]


def _verify_opendss_samples(net_map: dict, samples: list[dict]) -> dict:
    """Independently verify frozen violations and blind OOD-mitigated actions in 4x4 Carson OpenDSS."""
    def _run():
        ctx = dss_worker().DSS.NewContext()
        records = []
        max_pu = 0.0
        max_a = 0.0
        grouped: dict[tuple[str, float, float], list[dict]] = defaultdict(list)
        for item in samples:
            grouped[(item["net"], item["dr"], item["source"])].append(item)

        for (label, dr, src), batch in sorted(grouped.items()):
            _, n = net_map[label]
            c = build(n, "rated", dr, src)
            f = Tube(c)
            d = Audit(ctx, n, c)
            for item in batch:
                hr_idx = item["hour"] - 1
                for kind_tag, phase, lvl, expect_safe in (
                    ("frozen_both", item["frozen_phase"], item["frozen_lvl"], False),
                    ("ood_mitigated", item["safe_phase"], item["safe_lvl"], True),
                ):
                    req = np.zeros((len(n.parent), 3), complex)
                    req[c.active] = n.powers[hr_idx, c.active]
                    req[item["node"], phase] += item["power"] * lvl / STEPS
                    pt = f.point(req[c.active].reshape(1, -1))
                    v, src_i = d.solve(req)
                    lines = d.line_currents()
                    thermal = 1.0 - (lines / c.limits).max() if c.limits is not None else 1.0
                    slack = float(min(v.min() - 0.9, 1.1 - v.max(), 1.0 - src_i.max() / c.net.rated, thermal))
                    ids = np.flatnonzero(c.net.length_km)
                    dv = float(abs(v - abs(pt.v).reshape(-1, 3) / E).max())
                    di = float(max(
                        abs(src_i - abs(f.root(pt.i))).max(),
                        abs(lines[ids] - abs(c.currents(pt.i)[0, ids])).max(),
                    ))
                    if dv > 1e-7 or di > 1e-4 or (slack > 0) != (f.slack(pt).min() > 0):
                        raise ArithmeticError((item["net"], kind_tag, dv, di, slack))
                    if expect_safe and lvl > 0 and slack <= 0:
                        raise ArithmeticError(("Expected safe OOD action violated in OpenDSS", item, slack))
                    max_pu = max(max_pu, dv)
                    max_a = max(max_a, di)
                    records.append({
                        "net": label, "style": item["style"], "hour": item["hour"],
                        "source": src, "dr": dr, "role": kind_tag,
                        "phase": phase, "level": lvl, "margin": slack,
                        "error_pu": dv, "error_A": di,
                    })
        return {"count": len(records), "max_pu": max_pu, "max_A": max_a, "records": records}

    return run_dss(_run)


def _render_figure(diag_df: pd.DataFrame, summary_df: pd.DataFrame, out_png: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=160, facecolor="#ffffff")

    # Left panel: Anatomy of frozen early transfer failures (0-bit vs 2-bit vs dr04)
    labels = ["Frozen 0-bit\n(update, dr=0)", "Frozen 2-bit\n(both, dr=0)", "Early 2-bit\n(+dr=4%)"]
    keys = ["frozen_update_0b", "frozen_both_2b", "hardened_dr04"]
    smap = {r["strategy"]: r for _, r in summary_df.iterrows()}
    rural_v = [int(smap[k]["exact_viol_rural"]) for k in keys]
    urban_v = [int(smap[k]["exact_viol_urban"]) for k in keys]
    margin_only = [int(smap[k]["expired"]) - int(smap[k]["exact_viol"]) for k in keys]

    x = np.arange(len(labels))
    w = 0.52
    ax1.bar(x, rural_v, w, color="#0f766e", label="Rural exact violation")
    ax1.bar(x, urban_v, w, bottom=rural_v, color="#dc2626", label="Urban exact violation")
    ax1.bar(x, margin_only, w, bottom=np.array(rural_v) + np.array(urban_v), color="#cbd5e1", label="Certificate margin only")

    for i, k in enumerate(keys):
        tot = int(smap[k]["expired"])
        ex = int(smap[k]["exact_viol"])
        ax1.text(i, tot + 3.5, f"{tot} expired\n({ex} exact)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1e293b")

    ax1.set_title("A. Why Frozen 2-Bit Expires 3.7x More Often", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_ylabel("Expired late centers (out of 6,336)", fontsize=9.5, color="#334155")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0, 172)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.3)

    # Right panel: Blind Online Safety vs. Worst-Case Capacity Trade-off (Strict Two-Sided Noise)
    # Plot Uniform backoff reference line
    unif_pts = [smap["hardened_dr04"], smap["uniform_backoff_1"], smap["uniform_backoff_2"]]
    ax2.plot(
        [r["exact_viol"] for r in unif_pts],
        [100.0 * r["worst_capacity"] for r in unif_pts],
        linestyle="--", marker="s", ms=6, lw=1.6, color="#94a3b8",
        label="Uniform backoff (-0, -1, -2 steps, no OOD)",
        zorder=2,
    )
    # Plot OOD Pareto family with non-overlapping data-coordinate callouts
    vi_chain = [
        smap["hardened_dr04"],
        smap["band_ood_i_1"],
        smap["global_ood_vi_1"],
        smap["global_ood_vi_2"],
        smap["band_ood_vi_2"],
    ]
    ax2.plot(
        [r["exact_viol"] for r in vi_chain],
        [100.0 * r["worst_capacity"] for r in vi_chain],
        lw=2.0, color="#0f766e", alpha=0.88, zorder=3,
        label="Blind OOD-triggered fallback (zero leakage)",
    )
    ood_specs = [
        ("band_ood_v_1", "OOD(V only) -1\n(58 viol, 89.5%)", "#d97706", "^", (74, 85.4), False),
        ("band_ood_i_1", "OOD(I only) -1 (0 Urban, 92.8%)", "#0284c7", "D", (28, 95.3), True),
        ("global_ood_vi_1", "Global OOD(V+I) -1 (5 viol, 91.5%)", "#0f766e", "o", (18, 91.5), True),
        ("global_ood_vi_2", "Global OOD(V+I) -2 (2 viol, 88.4%)", "#0f766e", "o", (18, 88.1), True),
        ("band_ood_vi_2", "Band OOD(V+I) -2 (0 valid-bg, 83.4%)", "#16a34a", "o", (18, 80.5), True),
    ]
    for key, txt, col, mk, xy_text, bold in ood_specs:
        r = smap[key]
        xv, yv = r["exact_viol"], 100.0 * r["worst_capacity"]
        ax2.scatter([xv], [yv], color=col, marker=mk, s=58, zorder=5, edgecolors="#ffffff", linewidths=0.8)
        ax2.annotate(
            txt,
            xy=(xv, yv),
            xytext=xy_text,
            textcoords="data",
            fontsize=7.9,
            color="#0f172a" if bold else "#475569",
            fontweight="bold" if bold else "normal",
            va="center",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.85, shrinkA=2, shrinkB=4),
            zorder=6,
        )

    ax2.annotate(
        "Uniform -1 (4 viol, 84.7%)",
        xy=(smap["uniform_backoff_1"]["exact_viol"], 100.0 * smap["uniform_backoff_1"]["worst_capacity"]),
        xytext=(24, 84.6),
        textcoords="data",
        fontsize=7.7,
        color="#64748b",
        va="center",
        arrowprops=dict(arrowstyle="-", color="#cbd5e1", lw=0.8, shrinkA=2, shrinkB=4),
    )
    ax2.annotate(
        "Uniform -2 (1 bg-bad, 74.7%)",
        xy=(smap["uniform_backoff_2"]["exact_viol"], 100.0 * smap["uniform_backoff_2"]["worst_capacity"]),
        xytext=(15, 74.65),
        textcoords="data",
        fontsize=7.7,
        color="#64748b",
        va="center",
    )

    ax2.axhline(94.51, color="#cbd5e1", linestyle=":", lw=1.2)
    ax2.text(124, 93.75, "Oracle 2-bit (94.5%)", ha="right", va="top", fontsize=7.6, color="#64748b")

    ax2.set_title("B. Blind Online Safety vs. Worst-Case Capacity", fontsize=11, fontweight="bold", color="#0f172a", pad=10)
    ax2.set_xlabel("Exact physical violations (out of 6,336, worst-case noise)", fontsize=9.5, color="#334155")
    ax2.set_ylabel("Worst-case delivered capacity (%)", fontsize=9.5, color="#334155")
    ax2.set_xlim(-6, 128)
    ax2.set_ylim(72.5, 97.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", frameon=False, fontsize=8.0)

    fig.tight_layout(pad=1.4)
    fig.savefig(out_png, facecolor="#ffffff")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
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

    task_cache = {}
    for label, (area, n) in sorted(net_map.items()):
        plans = [p for p in design if p["name"] == label]
        dem0 = Tube(build(n, "rated", 0.0, 1.0)).demand()
        later_all = [r for p in plans for r in later_by_task[(label, p["style"])]]
        env_keys = sorted(
            {(r["dr"], r["source"]) for r in later_all}
            | {(0.0, u) for u in SOURCES}
            | {(0.04, u) for u in SOURCES}
        )
        f_cache = {k: Tube(build(n, "rated", k[0], k[1])) for k in env_keys}
        rated = float(f_cache[(0.0, 1.0)].rating)

        for p in plans:
            key = (label, p["style"])
            f_list = [(dr, f_cache[(dr, u)]) for u in SOURCES for dr in (0.0, 0.04)]
            env = fit_early_envelope(f_list, dem0[: p["through"]], p)

            lat_feats = {}
            ex_lvls = {}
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
                    _, ex = ladder(f, s_sub[need], p["node"], p["power"], steps=STEPS, rho=0.0, strict=True)
                    for ki, oi in enumerate(need):
                        ex_map[oi] = ex[ki].tolist()
                for i, r in enumerate(rows):
                    rk = (r["dr"], r["source"], r["index"])
                    hr_p = float(np.sum(s_sub[i].real))
                    lat_feats[rk] = (sv[i], ri[i], hr_p)
                    ex_lvls[rk] = ex_map.get(i, [STEPS, STEPS])

            task_cache[key] = {
                "area": area, "plan": p, "env": env, "rated": rated,
                "lat_feats": lat_feats, "ex_lvls": ex_lvls,
                "later": later_by_task[key],
            }

    # 1. Forensic diagnosis table for the 142 frozen_both + 38 frozen_update expired centers
    diag_rows = []
    for key, c in sorted(task_cache.items()):
        p = c["plan"]
        env = c["env"]
        for tag, mode in (("frozen_both_2b", "both"), ("frozen_update_0b", "update")):
            dec = decoder(env["tr0"], mode)
            for r in c["later"]:
                rk = (r["dr"], r["source"], r["index"])
                sv, ri, hr_p = c["lat_feats"][rk]
                ex_lvl = c["ex_lvls"][rk]
                res = evaluate_center_two_sided(r, sv, ri, c["rated"], ex_lvl, dec, mode, env)
                if res["expired"]:
                    sa, sl = res["safety_action"]
                    diag_rows.append({
                        "strategy": tag, "area": c["area"], "net": key[0], "style": key[1],
                        "group": r["group"], "hour": r["index"], "source": r["source"], "dr": r["dr"],
                        "action_phase": sa, "issued_level": sl, "certified_level": r["levels"][sa],
                        "exact_level": ex_lvl[sa], "over_steps": sl - r["levels"][sa],
                        "exact_viol": int(res["exact_viol"]),
                        "pre_cert": int(r["pre_cert"]),
                        "dem_exceeds_early": int(hr_p > env["early_max_p"]),
                        "dem_ratio": round(hr_p / max(env["early_max_p"], 1.0), 4),
                    })
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(OUT / "online_diagnosis.csv", index=False)

    # 2. Evaluate all 14 zero-magic-constant blind online strategies under strict two-sided noise
    summary_rows = []
    dss_candidates = []
    for sname, mode, cfg in STRATEGIES:
        use_dr04 = cfg.get("use_dr04", True)
        causal = cfg.get("causal", False)
        ev_kwargs = {k: v for k, v in cfg.items() if k not in ("use_dr04", "causal")}

        tot_req = tot_srv_w = tot_srv_b = 0
        tot_exp = exp_r = exp_u = 0
        tot_exv = exv_r = exv_u = exv_valid_bg = 0
        tot_ref = tot_og = tot_op = 0

        for key, c in sorted(task_cache.items()):
            env0 = c["env"]
            # Copy envelope for causal rolling without mutating cache
            env_cur = {
                "g_vmin": env0["g_vmin"].copy(),
                "g_vmax": env0["g_vmax"].copy(),
                "g_imax": env0["g_imax"].copy(),
                "b_vmin": {b: a.copy() for b, a in env0["b_vmin"].items()},
                "b_vmax": {b: a.copy() for b, a in env0["b_vmax"].items()},
                "b_imax": {b: a.copy() for b, a in env0["b_imax"].items()},
            }
            cur_tr = list(env0["tr0"] + env0["tr4"]) if use_dr04 else list(env0["tr0"])
            by_grp = defaultdict(list)
            for r in c["later"]:
                by_grp[r["group"]].append(r)

            for grp in sorted(by_grp.keys()):
                dec = decoder(cur_tr, mode)
                for r in by_grp[grp]:
                    rk = (r["dr"], r["source"], r["index"])
                    sv, ri, _ = c["lat_feats"][rk]
                    ex_lvl = c["ex_lvls"][rk]
                    res = evaluate_center_two_sided(
                        r, sv, ri, c["rated"], ex_lvl, dec, mode, env_cur, **ev_kwargs,
                    )
                    tot_req += res["request_mW"]
                    tot_srv_w += res["served_worst_mW"]
                    tot_srv_b += res["served_best_mW"]
                    tot_exp += int(res["expired"])
                    tot_exv += int(res["exact_viol"])
                    tot_ref += int(res["refused_worst"])
                    tot_og += int(res["ood_g"])
                    tot_op += int(res["ood_p"])
                    if r["pre_cert"] and res["exact_viol"]:
                        exv_valid_bg += 1
                    if c["area"] == "Rural":
                        exp_r += int(res["expired"])
                        exv_r += int(res["exact_viol"])
                    else:
                        exp_u += int(res["expired"])
                        exv_u += int(res["exact_viol"])

                    # Collect representative OpenDSS cross-check candidates from global_ood_vi_2
                    # where frozen_both violated but OOD backed off to a safe level!
                    if sname == "global_ood_vi_2" and not res["exact_viol"] and res["ood_g"]:
                        dec_frz = decoder(env0["tr0"], "both")
                        frz_res = evaluate_center_two_sided(r, sv, ri, c["rated"], ex_lvl, dec_frz, "both", env0)
                        if frz_res["exact_viol"]:
                            fa, fl = frz_res["safety_action"]
                            sa, sl = res["safety_action"]
                            dss_candidates.append({
                                "area": c["area"], "net": key[0], "style": key[1],
                                "node": c["plan"]["node"], "power": c["plan"]["power"],
                                "hour": r["index"], "source": r["source"], "dr": r["dr"],
                                "frozen_phase": fa, "frozen_lvl": fl,
                                "safe_phase": sa, "safe_lvl": sl, "exact_viol": True,
                            })

                if causal:
                    cur_tr.extend(by_grp[grp])
                    for r in by_grp[grp]:
                        sv, ri, _ = c["lat_feats"][(r["dr"], r["source"], r["index"])]
                        env_cur["g_vmin"] = np.minimum(env_cur["g_vmin"], sv)
                        env_cur["g_vmax"] = np.maximum(env_cur["g_vmax"], sv)
                        env_cur["g_imax"] = np.maximum(env_cur["g_imax"], ri)
                        for w in words(r, mode):
                            b = w[1]
                            if b in env_cur["b_vmin"]:
                                env_cur["b_vmin"][b] = np.minimum(env_cur["b_vmin"][b], sv)
                                env_cur["b_vmax"][b] = np.maximum(env_cur["b_vmax"][b], sv)
                                env_cur["b_imax"][b] = np.maximum(env_cur["b_imax"][b], ri)

        summary_rows.append({
            "strategy": sname, "mode": mode, "n": 6336,
            "worst_capacity": tot_srv_w / tot_req,
            "best_capacity": tot_srv_b / tot_req,
            "expired": tot_exp, "expired_rural": exp_r, "expired_urban": exp_u,
            "exact_viol": tot_exv, "exact_viol_rural": exv_r, "exact_viol_urban": exv_u,
            "exact_viol_valid_bg": exv_valid_bg,
            "refused_worst": tot_ref,
            "ood_guaranteed": tot_og, "ood_possible": tot_op,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT / "online_summary.csv", index=False)

    # 3. Independent OpenDSS 4x4 Carson spot-checks (1 per unique (net, style, source) mitigated violation)
    seen = set()
    picked = []
    for item in dss_candidates:
        sk = (item["net"], item["style"], item["source"])
        if sk not in seen:
            seen.add(sk)
            picked.append(item)
    dss_audit = _verify_opendss_samples(net_map, picked)
    pd.DataFrame(dss_audit["records"]).to_csv(OUT / "online_dss.csv", index=False)

    audit_summary = {
        "n_drift_centers": 6336,
        "n_valid_background_centers": 6334,
        "frozen_both_expired": int(summary_df.loc[summary_df.strategy == "frozen_both_2b", "expired"].iloc[0]),
        "frozen_both_exact_viol": int(summary_df.loc[summary_df.strategy == "frozen_both_2b", "exact_viol"].iloc[0]),
        "frozen_update_expired": int(summary_df.loc[summary_df.strategy == "frozen_update_0b", "expired"].iloc[0]),
        "global_ood_vi_1_exact_viol": int(summary_df.loc[summary_df.strategy == "global_ood_vi_1", "exact_viol"].iloc[0]),
        "global_ood_vi_1_worst_cap": round(float(summary_df.loc[summary_df.strategy == "global_ood_vi_1", "worst_capacity"].iloc[0]), 6),
        "global_ood_vi_2_exact_viol": int(summary_df.loc[summary_df.strategy == "global_ood_vi_2", "exact_viol"].iloc[0]),
        "global_ood_vi_2_worst_cap": round(float(summary_df.loc[summary_df.strategy == "global_ood_vi_2", "worst_capacity"].iloc[0]), 6),
        "band_ood_vi_2_exact_viol_valid_bg": int(summary_df.loc[summary_df.strategy == "band_ood_vi_2", "exact_viol_valid_bg"].iloc[0]),
        "band_ood_vi_abstain_exact_viol": int(summary_df.loc[summary_df.strategy == "band_ood_vi_abstain", "exact_viol"].iloc[0]),
        "opendss_checks": dss_audit["count"],
        "opendss_max_pu": dss_audit["max_pu"],
        "opendss_max_A": dss_audit["max_A"],
    }
    (OUT / "online_audit.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf8")

    # 4. Render crisp 2-panel publication figure & copy to evidence/
    _render_figure(diag_df, summary_df, OUT / "online_frontier.png")
    for fname in ("online_diagnosis.csv", "online_summary.csv", "online_dss.csv", "online_audit.json", "online_frontier.png"):
        shutil.copy2(OUT / fname, EVIDENCE / fname)

    print(summary_df[["strategy", "worst_capacity", "expired", "exact_viol", "exact_viol_valid_bg", "ood_guaranteed", "ood_possible"]].to_string(index=False))
    print("\nAUDIT:", json.dumps(audit_summary, indent=2))


if __name__ == "__main__":
    main()
