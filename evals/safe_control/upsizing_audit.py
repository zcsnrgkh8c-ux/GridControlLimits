"""Reproducible paired conductor-upsizing audit:
1. Two-bus fixed-length Group II (27.32 m, 10 -> 35 mm2, 75 A) meter-precision x bit-budget contrast
   and 12 cross-section comparisons (constant 75 A vs. section ampacity).
2. Multi-bus 176-group paired upsizing (185 -> 240 mm2, 450 -> 538 A) across 18 eligible European
   feeders (3,186 centers) under discrete sources {0.98, 1.00, 1.02} pu and +/-1% background disks.
3. Fine-step (0.001 pp) terminal-segment refinement on Rural_T61387 group 73 verifying the exact
   critical meter half-width intervals [0.5718098, 0.5722574) mpu and [2.424020, 2.424715) mpu.
"""

from __future__ import annotations

import json
from dataclasses import replace
import numpy as np
import pandas as pd

from gridlimits import E, EMF, Tube, Circuit
from gridlimits.physics import TABLE, carson, build
from gridlimits.ramp import ladder
from evals.fidelity.study import ROOT
from evals.min_information.exact import states
from evals.safe_control.build import datasets, SOURCES, RHO

OUT = ROOT / "outputs" / "baselines"
EPS_BASE_MPU = 1.0


def _solve_2bus_v(p_states: np.ndarray, L_km: float, area: int):
    emf = EMF / E * 230.0
    t_mat = np.vstack((np.eye(3), -np.ones(3)))
    z = t_mat.T @ (L_km * carson(TABLE[area][0], area, spacing=0.30)) @ t_mat
    v = emf
    for _ in range(100):
        i = np.conj(p_states / v)
        u = emf - i @ z.T
        if abs(u - v).max() < 1e-13:
            break
        v = u
    return abs(u) / 230.0, z


def _max_safe_2bus(p_states: np.ndarray, z: np.ndarray, amp_lim: float, step_W: int = 25) -> np.ndarray:
    emf = EMF / E * 230.0
    a_op = np.exp(1j * 2 * np.pi / 3)
    out = np.zeros((3, 3), dtype=int)
    for s_idx in range(3):
        for ph in range(3):
            lo, hi = 0, 2400
            while lo < hi:
                mid = (lo + hi + 1) // 2
                p_vec = p_states[s_idx].copy()
                p_vec[ph] += mid * step_W
                v = emf
                for _ in range(100):
                    i = np.conj(p_vec / v)
                    u = emf - i @ z.T
                    if abs(u - v).max() < 1e-12:
                        break
                    v = u
                i = np.conj(p_vec / u)
                in_abs = abs(-i.sum())
                vmag = abs(u) / 230.0
                v1 = (u[0] + a_op * u[1] + a_op**2 * u[2]) / 3.0
                v2 = (u[0] + a_op**2 * u[1] + a_op * u[2]) / 3.0
                nsr = abs(v2) / abs(v1)
                ok = (
                    vmag.min() >= 0.95
                    and vmag.max() <= 1.05
                    and nsr <= 0.02
                    and max(abs(i).max(), in_abs) <= amp_lim
                )
                if ok:
                    lo = mid
                else:
                    hi = mid - 1
            out[s_idx, ph] = lo * step_W
    return out


def _cap_at_bits_2bus(y: np.ndarray, mat: np.ndarray, eps_mpu: float) -> tuple[int, int, int]:
    sep = [[abs(y[a] - y[b]).max() * 1000.0 > 2.0 * eps_mpu for b in range(3)] for a in range(3)]
    c0 = int(max(mat[:, ph].min() for ph in range(3)))
    c1 = c0
    for single in range(3):
        other = [x for x in range(3) if x != single]
        if all(sep[single][o] for o in other):
            v_single = int(mat[single].max())
            v_other = int(max(min(mat[o, ph] for o in other) for ph in range(3)))
            c1 = max(c1, min(v_single, v_other))
    c2 = c1
    if all(sep[a][b] for a in range(3) for b in range(a + 1, 3)):
        c2 = int(min(mat[s].max() for s in range(3)))
    return c0, c1, c2


def run_two_bus_precision_audit() -> tuple[pd.DataFrame, dict]:
    p2 = states("II")
    L_km = 0.050 / TABLE[10][0]  # 27.3224 m

    y10, z10 = _solve_2bus_v(p2, L_km, 10)
    m10 = _max_safe_2bus(p2, z10, 75.0, 25)
    c0_base = _cap_at_bits_2bus(y10, m10, 2.0)[2]

    y35, z35 = _solve_2bus_v(p2, L_km, 35)
    m35 = _max_safe_2bus(p2, z35, 75.0, 25)
    pair_dists = [float(abs(y35[a] - y35[b]).max() * 1000.0) for a, b in [(0, 1), (0, 2), (1, 2)]]
    min_dist = min(pair_dists)
    crit_eps = min_dist / 2.0

    rows = []
    for eps_mpu in (2.00, 1.85, 1.84):
        c0, c1, c2 = _cap_at_bits_2bus(y35, m35, eps_mpu)
        rows.append({
            "eps_mpu": eps_mpu,
            "cap_0b_kW": round(c0 / 1000.0, 3),
            "cap_1b_kW": round(c1 / 1000.0, 3),
            "cap_2b_kW": round(c2 / 1000.0, 3),
            "retains_C0": int(c2 >= c0_base),
            "min_bits_to_retain_C0": 2 if c2 >= c0_base else -1,
        })

    # 12 cross-section comparisons: Group I & II across 6 upsized Nexans sizes (16, 25, 35, 50, 70, 95)
    areas_up = [16, 25, 35, 50, 70, 95]
    drops_const75 = 0
    drops_rated = 0
    for grp in ("I", "II"):
        pg = states(grp)
        yg10, zg10 = _solve_2bus_v(pg, L_km, 10)
        mg10 = _max_safe_2bus(pg, zg10, 75.0, 25)
        base_g = _cap_at_bits_2bus(yg10, mg10, 2.0)[2]
        for a in areas_up:
            ya, za = _solve_2bus_v(pg, L_km, a)
            ma75 = _max_safe_2bus(pg, za, 75.0, 25)
            if _cap_at_bits_2bus(ya, ma75, 2.0)[2] < base_g:
                drops_const75 += 1
            mar = _max_safe_2bus(pg, za, float(TABLE[a][1]), 25)
            if _cap_at_bits_2bus(ya, mar, 2.0)[2] < base_g:
                drops_rated += 1

    return pd.DataFrame(rows), {
        "baseline_C0_kW": round(float(c0_base) / 1000.0, 3),
        "min_pair_dist_mpu": round(float(min_dist), 6),
        "crit_eps_mpu": round(float(crit_eps), 6),
        "cross_section_12_const75_drops": int(drops_const75),
        "cross_section_12_rated_drops": int(drops_rated),
    }


def build_upsized_185_to_240(net, dr: float, source: float, segs: set[int]) -> Circuit:
    active = net.has_load.copy()
    active[0] = True
    n = replace(net, has_load=active, z=net.z + dr * net.z.real)
    primitive = np.zeros((len(n.parent), 4, 4), complex)
    limits = np.full((len(n.parent), 4), np.inf)
    for j, L in enumerate(n.length_km):
        if not L:
            continue
        r = net.z[j].real / L
        areas = [min(TABLE, key=lambda size: abs(TABLE[size][0] - v)) for v in r]
        if j in segs:
            r_use = np.where(np.array(areas) == 185, TABLE[240][0], r)
            areas_use = [240 if a == 185 else a for a in areas]
        else:
            r_use = r
            areas_use = areas
        primitive[j] = L * carson(r_use * (1.0 + dr), areas_use)
        limits[j] = [TABLE[k][1] for k in areas_use]
    return Circuit(n, primitive=primitive, source_pu=source, limits=limits)


def _group_crit_eps_mpu(levels: np.ndarray, h: np.ndarray, b: np.ndarray, target: int) -> tuple[bool, int, float]:
    ok_a = levels[:, 0] >= target
    ok_b = levels[:, 1] >= target
    if not (ok_a | ok_b).all():
        return False, -1, -np.inf
    if ok_a.all() or ok_b.all():
        return True, 0, np.inf
    bad_a = np.flatnonzero(~ok_a)
    bad_b = np.flatnonzero(~ok_b)
    diff = np.abs(h[bad_a, None, :] - h[None, bad_b, :]) - b[bad_a, None, :] - b[None, bad_b, :]
    crit = 0.5 * float(diff.max(axis=2).min()) * 1000.0
    return True, 1, crit


def _max_guaranteed_level(levels: np.ndarray, h: np.ndarray, b: np.ndarray, eps_mpu: float, max_k: int) -> int:
    lo, hi = 0, max_k
    while lo < hi:
        mid = (lo + hi + 1) // 2
        feas, bits, crit = _group_crit_eps_mpu(levels, h, b, mid)
        if feas and (bits == 0 or eps_mpu < crit):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _certify_step_vec(f: Tube, s_g: np.ndarray, node: int, base_p: np.ndarray, target_p: np.ndarray, phase: int) -> np.ndarray:
    """Certify [base_p[i], target_p[i]] for each sample i (supports scalar or per-sample base/target)."""
    j = f.index(node, phase)
    out = np.zeros(len(s_g), dtype=bool)
    for i in range(len(s_g)):
        s_one = s_g[i : i + 1]
        d_one = abs(s_one) * RHO
        bp = float(base_p[i])
        tp = float(target_p[i])
        left = f.point(s_one) if bp == 0.0 else f.injection(s_one, j, bp)

        def cert(x, y, lpt, depth):
            try:
                right = f.injection(s_one, j, y)
                safe = bool(f.enclose(lpt, right, d_one)[0][0])
            except ArithmeticError:
                if not depth:
                    return False
                safe = False
                right = None
            if safe:
                return True
            if right is not None:
                ok_r, bad_r, _, _ = f.enclose(right, right, d_one)
                if bool(bad_r[0]) or not bool(ok_r[0]):
                    return False
            if not depth:
                return False
            mid = 0.5 * (x + y)
            if not cert(x, mid, lpt, depth - 1):
                return False
            m_pt = f.injection(s_one, j, mid)
            return cert(mid, y, m_pt, depth - 1)

        out[i] = cert(bp, tp, left, 4)
    return out


def run_g73_refinement(net, p, dr, s_g, segs_185, old_data, new_data) -> tuple[pd.DataFrame, dict]:
    """Refine terminal 1-pp segment on Rural_T61387 group 73 down to 0.001 pp."""
    power = p["power"]
    n_hours = len(s_g)
    fine_levels = {}
    for tag, is_new, (lvls_1pp, h4, b4) in (("old", False, old_data), ("new", True, new_data)):
        lvls_fine = np.zeros((3 * n_hours, 2), dtype=int)
        for s_i, src in enumerate(SOURCES):
            circ = build_upsized_185_to_240(net, dr, src, segs_185) if is_new else build(net, "rated", dr, src)
            f = Tube(circ)
            for ph in (0, 1):
                lo = np.zeros(n_hours, dtype=int)
                hi = np.full(n_hours, 999, dtype=int)
                base_pct = lvls_1pp[s_i * n_hours : (s_i + 1) * n_hours, ph].astype(int)
                done = base_pct >= 100
                lo[done] = 0
                hi[done] = 0
                base_p = power * base_pct / 100.0
                for _ in range(10):
                    active = np.flatnonzero(lo < hi)
                    if not len(active):
                        break
                    mid = (lo[active] + hi[active] + 1) // 2
                    tp = power * (base_pct[active] + mid / 1000.0) / 100.0
                    ok = _certify_step_vec(f, s_g[active], p["node"], base_p[active], tp, ph)
                    lo[active[ok]] = mid[ok]
                    hi[active[~ok]] = mid[~ok] - 1
                lvls_fine[s_i * n_hours : (s_i + 1) * n_hours, ph] = np.where(done, 100000, base_pct * 1000 + lo)
        fine_levels[tag] = (lvls_fine, h4, b4)

    step_rows = []
    for step_pp, mult in [(1.0, 1000), (0.1, 100), (0.01, 10), (0.001, 1)]:
        o_lv = fine_levels["old"][0] // mult
        n_lv = fine_levels["new"][0] // mult
        max_k = 100000 // mult
        c_old = _max_guaranteed_level(o_lv, fine_levels["old"][1], fine_levels["old"][2], 0.572, max_k) * step_pp
        c_new = _max_guaranteed_level(n_lv, fine_levels["new"][1], fine_levels["new"][2], 0.572, max_k) * step_pp
        step_rows.append({
            "step_pp": step_pp,
            "before_pct_at_0p572": round(c_old, 4),
            "after_pct_at_0p572": round(c_new, 4),
            "diff_pp": round(c_new - c_old, 4),
        })

    o_lv, o_h, o_b = fine_levels["old"]
    n_lv, n_h, n_b = fine_levels["new"]
    old_full = int(o_lv.max(axis=1).min()) / 1000.0
    new_full = int(n_lv.max(axis=1).min()) / 1000.0
    old_0572 = _max_guaranteed_level(o_lv, o_h, o_b, 0.572, 100000) / 1000.0
    new_0572 = _max_guaranteed_level(n_lv, n_h, n_b, 0.572, 100000) / 1000.0
    old_1000 = _max_guaranteed_level(o_lv, o_h, o_b, 1.000, 100000) / 1000.0
    new_1000 = _max_guaranteed_level(n_lv, n_h, n_b, 1.000, 100000) / 1000.0

    # Also check root-A only and root-A + legacy a0 at 100% cap (1 pp step) on g73 after upsizing!
    n_1pp = new_data[0]
    n_h4, n_b4 = new_data[1], new_data[2]
    g73_old_1pp = _max_guaranteed_level(old_data[0], old_data[1], old_data[2], 1.0, 100)
    g73_new_fix = int(max(n_1pp[:, 0].min(), n_1pp[:, 1].min()))
    g73_new_rootA = _max_guaranteed_level(n_1pp, n_h4[:, :1], n_b4[:, :1], 1.0, 100)
    g73_new_4read = _max_guaranteed_level(n_1pp, n_h4, n_b4, 1.0, 100)

    cand_eps = set()
    for lv, h, b in (fine_levels["old"], fine_levels["new"]):
        for k in np.unique(lv):
            _, bits, crit = _group_crit_eps_mpu(lv, h, b, int(k))
            if bits == 1 and crit > 0:
                cand_eps.add(crit)
    pts = sorted(cand_eps)
    drop_intervals = []
    for a, c in zip([0.0] + pts, pts + [10.0]):
        if c - a < 1e-10:
            continue
        mid = 0.5 * (a + c)
        co = _max_guaranteed_level(o_lv, o_h, o_b, mid, 100000) / 1000.0
        cn = _max_guaranteed_level(n_lv, n_h, n_b, mid, 100000) / 1000.0
        if cn < co - 1e-9:
            drop_intervals.append({
                "lo_mpu": round(float(a), 7),
                "hi_mpu": round(float(c), 7),
                "width_mpu": round(float(c - a), 7),
                "width_mV": round(float((c - a) * 1e-3 * E * 1000.0), 4),
                "before_pct": round(float(co), 4),
                "after_pct": round(float(cn), 4),
                "drop_pp": round(float(cn - co), 4),
                "drop_W": round(float((cn - co) / 100.0 * power), 2),
            })

    return pd.DataFrame(step_rows), {
        "power_kW": round(float(power) / 1000.0, 3),
        "n_centers": int(3 * n_hours),
        "at_1pp_old_4read_pct": int(g73_old_1pp),
        "at_1pp_new_fixed_pct": int(g73_new_fix),
        "at_1pp_new_rootA_pct": int(g73_new_rootA),
        "at_1pp_new_4read_pct": int(g73_new_4read),
        "full_before_pct": round(float(old_full), 3),
        "full_after_pct": round(float(new_full), 3),
        "eps_0p572_before_pct": round(float(old_0572), 3),
        "eps_0p572_after_pct": round(float(new_0572), 3),
        "eps_1p000_before_pct": round(float(old_1000), 3),
        "eps_1p000_after_pct": round(float(new_1000), 3),
        "drop_intervals": drop_intervals,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df_2b, info_2b = run_two_bus_precision_audit()
    df_2b.to_csv(OUT / "two_bus_precision_bits.csv", index=False)

    mb_rows = []
    g73_bundle = None
    n_total = n_no_len = n_no_185 = 0
    feeders = set()
    total_centers = 0

    # Vectorize per dataset batch (one ladder(..., steps=120) call covers BOTH 100% and 120%!)
    for net, p, kind, dr, s, g, sub in datasets():
        cur = p["node"]
        pos_path = []
        segs_185 = set()
        while cur > 0:
            L = net.length_km[cur]
            if L > 0:
                pos_path.append(cur)
                r_km = net.z[cur].real / L
                areas = [min(TABLE, key=lambda sz: abs(TABLE[sz][0] - v)) for v in r_km]
                if any(a == 185 for a in areas):
                    segs_185.add(cur)
            cur = int(net.parent[cur])

        uniq_g = np.unique(g)
        if not pos_path:
            n_total += len(uniq_g)
            n_no_len += len(uniq_g)
            continue
        if not segs_185:
            n_total += len(uniq_g)
            n_no_185 += len(uniq_g)
            continue

        # Vectorized evaluation across entire batch s for all 3 sources, old & new
        site = p["site"]
        power120 = p["power"] * 1.2
        batch_out = {}
        for tag, is_new in (("old", False), ("new", True)):
            lv_list, h_list, b_list = [], [], []
            for src in SOURCES:
                circ = build_upsized_185_to_240(net, dr, src, segs_185) if is_new else build(net, "rated", dr, src)
                f = Tube(circ)
                pt = f.point(s)
                y = abs(pt.v.reshape(len(s), -1, 3)) / E
                _, _, dv, _ = f.enclose(pt, pt, abs(s) * RHO)
                b = dv.reshape(len(s), -1, 3) / E
                _, lv120 = ladder(f, s, p["node"], power120, steps=120, rho=RHO)
                h4 = np.column_stack([y[:, 0, 0], y[:, site, 0], y[:, site, 1], y[:, site, 2]])
                b4 = np.column_stack([b[:, 0, 0], b[:, site, 0], b[:, site, 1], b[:, site, 2]])
                lv_list.append(lv120)
                h_list.append(h4)
                b_list.append(b4)
            batch_out[tag] = (lv_list, h_list, b_list)

        for ug in uniq_g:
            n_total += 1
            mask = (g == ug)
            n_h = int(mask.sum())
            feeders.add(net.label)
            total_centers += 3 * n_h

            o120 = np.vstack([arr[mask] for arr in batch_out["old"][0]])
            oh4 = np.vstack([arr[mask] for arr in batch_out["old"][1]])
            ob4 = np.vstack([arr[mask] for arr in batch_out["old"][2]])
            n120 = np.vstack([arr[mask] for arr in batch_out["new"][0]])
            nh4 = np.vstack([arr[mask] for arr in batch_out["new"][1]])
            nb4 = np.vstack([arr[mask] for arr in batch_out["new"][2]])

            o100 = np.minimum(o120, 100)
            n100 = np.minimum(n120, 100)

            old_4r_100 = _max_guaranteed_level(o100, oh4, ob4, EPS_BASE_MPU, 100)
            new_4r_100 = _max_guaranteed_level(n100, nh4, nb4, EPS_BASE_MPU, 100)
            f100, b100, c100 = _group_crit_eps_mpu(n100, nh4, nb4, old_4r_100)
            bits_100 = -1 if (not f100 or (b100 == 1 and EPS_BASE_MPU >= c100)) else b100

            old_4r_120 = _max_guaranteed_level(o120, oh4, ob4, EPS_BASE_MPU, 120)
            new_4r_120 = _max_guaranteed_level(n120, nh4, nb4, EPS_BASE_MPU, 120)
            f120, b120, c120 = _group_crit_eps_mpu(n120, nh4, nb4, old_4r_120)
            bits_120 = -1 if (not f120 or (b120 == 1 and EPS_BASE_MPU >= c120)) else b120

            mb_rows.append({
                "kind": kind, "net": net.label, "style": p["style"], "group": int(ug),
                "n_centers": 3 * n_h, "power_W": round(p["power"], 2),
                "old_full_100": int(o100.max(axis=1).min()),
                "new_full_100": int(n100.max(axis=1).min()),
                "old_fix_100": int(max(o100[:, 0].min(), o100[:, 1].min())),
                "new_fix_100": int(max(n100[:, 0].min(), n100[:, 1].min())),
                "old_4r_100": old_4r_100, "new_4r_100": new_4r_100, "bits_retain_100": bits_100,
                "old_4r_120": old_4r_120, "new_4r_120": new_4r_120, "bits_retain_120": bits_120,
            })

            if net.label == "Rural_T61387" and kind == "drift" and p["style"] == "remote" and int(ug) == 73:
                g73_bundle = (net, p, dr, s[mask], segs_185, (o100, oh4, ob4), (n100, nh4, nb4))

    df_mb = pd.DataFrame(mb_rows)
    df_mb.to_csv(OUT / "multibus_upsizing_176.csv", index=False)

    df_g73, info_g73 = run_g73_refinement(*g73_bundle)
    df_g73.to_csv(OUT / "multibus_g73_refinement.csv", index=False)

    def _agg(col_old, col_new, col_bits):
        rise = int((df_mb[col_new] > df_mb[col_old]).sum())
        same = int((df_mb[col_new] == df_mb[col_old]).sum())
        drop = int((df_mb[col_new] < df_mb[col_old]).sum())
        pos = df_mb[df_mb[col_old] > 0]
        return {
            "rise": rise, "same": same, "drop": drop,
            "n_pos_old": int(len(pos)),
            "fixed_phase_0b": int((pos[col_bits] == 0).sum()),
            "need_1b": int((pos[col_bits] == 1).sum()),
            "impossible": int((pos[col_bits] < 0).sum()),
        }

    summary = {
        "two_bus_precision": info_2b,
        "multibus_eligibility": {
            "total_groups": n_total, "no_pos_path": n_no_len, "no_185_seg": n_no_185,
            "eligible_groups": len(df_mb), "eligible_feeders": len(feeders),
            "eligible_centers": total_centers,
        },
        "multibus_100pct_1pp": _agg("old_4r_100", "new_4r_100", "bits_retain_100"),
        "multibus_120pct_1pp": _agg("old_4r_120", "new_4r_120", "bits_retain_120"),
        "g73_refinement": info_g73,
    }
    (OUT / "multibus_upsizing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
