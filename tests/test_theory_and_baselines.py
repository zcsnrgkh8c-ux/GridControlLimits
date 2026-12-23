"""Verification tests for box-model Theorem 2, conflict-set critical resistance,
fixed-length conductor upsizing, Stage 10 strong baselines, Stage 10b sensor-location
& equal-capacity audit, and continuous source-voltage interval [0.98, 1.02] pu contraction.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from gridlimits import E, Tube, read_data
from gridlimits.physics import build
from evals.fidelity.study import ROOT, two_bus
from evals.safe_control.build import EPS, VALID, menu

BASE_OUT = ROOT / "outputs" / "baselines"
CONT_OUT = ROOT / "outputs" / "continuous_source"


def test_stage10_measurement_box_propagates_contraction_radius():
    """Confirm build.menu() adds contraction radius dv/E on top of meter error EPS."""
    plans = json.loads((VALID / "plans.json").read_bytes())
    p = plans[0]
    nets, _ = read_data("Rural")
    net = next(n for n in nets if n.label == p["name"])
    f = Tube(build(net, "rated", 0.0, 1.0))
    s = f.demand()[:4]
    recs = menu(f, s, p)
    for r in recs:
        half_w = 0.5 * (r["hi"] - r["lo"])
        assert np.isclose(r["root_pu"] - r["lo"], half_w, atol=1e-12)
        assert np.isclose(r["hi"] - r["root_pu"], half_w, atol=1e-12)
        assert half_w > EPS, "Composite reading radius must strictly exceed bare meter noise EPS"


def test_theorem2_helly_blind_zone_and_conflict_boundaries():
    """Verify Stage 01 neutral-shift split, Group I 14.5 kW 2-bit jump, and Group II 17.25 mOhm witness."""
    g1_orig = two_bus("I", 0.01, "original")
    g1_coup = two_bus("I", 0.01, "coupled")
    g2_rated_hi = two_bus("II", 0.05, "rated")
    g2_rated_lo = two_bus("II", 0.01, "rated")

    assert g1_orig["all_overlap"] == 1 and g1_orig["voltage_W"] == g1_orig["fixed_W"]
    assert g1_coup["all_overlap"] == 0 and g1_coup["voltage_W"] == g1_coup["full_W"]
    assert g2_rated_hi["all_overlap"] == 0 and g2_rated_hi["voltage_W"] == g2_rated_hi["full_W"]
    assert g2_rated_lo["all_overlap"] == 1 and g2_rated_lo["voltage_W"] == g2_rated_lo["fixed_W"]
    collapse_pct = 100.0 * (g2_rated_hi["voltage_W"] - g2_rated_lo["voltage_W"]) / g2_rated_hi["voltage_W"]
    assert np.isclose(collapse_pct, 29.188, atol=0.05)

    conf = json.loads((BASE_OUT / "conflict_boundaries.json").read_bytes())
    assert conf["group1_rated_50mOhm_bits"] == {"12000W": 1, "14475W": 1, "14500W": 2}
    ac_cut = conf["group2_rated_pair_cutoffs_ac_mOhm"]["AC"]
    ab_cut = conf["group2_rated_pair_cutoffs_ac_mOhm"]["AB"]
    assert ac_cut > 17.25 > ab_cut
    w = conf["group2_17p25mOhm_witness"]
    assert w["all_overlap"] == 0
    assert w["dists_mpu"]["AC"] <= 4.0 and w["dists_mpu"]["AB"] > 4.0
    assert w["full_W"] == 14775 and w["voltage_W"] == 10175


def test_fixed_length_conductor_upsizing_conditional_reversal():
    """Identical reading spread at 35 mm^2 collapses capacity under 75 A but rises to 28.725 kW under 158 A."""
    df = pd.read_csv(BASE_OUT / "fixed_length_upsizing.csv")
    g2_35_75 = df[(df["group"] == "II") & (df["area_mm2"] == 35) & (df["mode"] == "constant_75A")].iloc[0]
    g2_35_158 = df[(df["group"] == "II") & (df["area_mm2"] == 35) & (df["mode"] == "section_rating")].iloc[0]

    assert np.isclose(g2_35_75["max_pair_mpu"], g2_35_158["max_pair_mpu"], atol=1e-9)
    assert g2_35_75["max_pair_mpu"] < 4.0
    assert int(g2_35_75["sensed_W"]) == 10200 and str(g2_35_75["bits_at_12kW"]) == "infeasible"
    assert int(g2_35_158["sensed_W"]) == 28725 and str(g2_35_158["bits_at_12kW"]) == "0"


def test_analytical_fourwire_rcrit_accuracy():
    """Closed-form four-wire R_crit matches exact nonlinear AC within < 1.0% everywhere."""
    df = pd.read_csv(BASE_OUT / "analytical_fourwire.csv")
    digest = json.loads((BASE_OUT / "summary.json").read_bytes())["analytical_fourwire"]

    assert len(df) == 26
    assert df["rel_err_pct"].max() < 1.0
    assert df["task_rel_err_pct"].max() < 1.0
    assert digest["max_task_rel_err_pct"] < 1.0
    assert np.isclose(digest["gamma_4w_kappa1_s030"], 2.6701, atol=0.001)
    assert np.isclose(digest["group1_R001_carson_mpu"], 4.6655, atol=0.001)
    assert np.isclose(digest["group2_R001_carson_mpu"], 2.3255, atol=0.001)
    ext = digest["extreme_pf02_kappa2"]
    assert np.isclose(ext["gamma_row_range"], 16.7092, atol=0.005)
    assert ext["rel_err_pct"] < 0.05
    sp = df[df.sweep == "spacing"]
    assert (sp[sp.group == "I"]["blind_at_R001"] == 0).all()
    assert (sp[sp.group == "II"]["blind_at_R001"] == 1).all()


def test_corollary1_upsizing_90A_counterexample_and_reading_scopes():
    """Verify Corollary 1 at C0 (90 A counterexample to 12 kW target) and Table V reading scopes."""
    df = pd.read_csv(BASE_OUT / "upsizing_counterexample.csv")
    assert len(df) == 14
    # Corollary 1 exact iff holds on every row (25 W and 1 W grids): net_change < 0 iff common_safe_at_C0 == 0
    assert ((df["net_change_W"] < 0) == (df["common_safe_at_C0"] == 0)).all()

    r90_25 = df[(df["step_W"] == 25) & (df["ceiling_A"] == 90)].iloc[0]
    assert int(r90_25["net_change_W"]) == -900
    assert int(r90_25["action_gain_at_old_obs_W"]) == 3725
    assert int(r90_25["obs_loss_at_new_act_W"]) == -4625
    assert int(r90_25["common_safe_at_12kW"]) == 1 and int(r90_25["common_safe_at_C0"]) == 0

    r90_1 = df[(df["step_W"] == 1) & (df["ceiling_A"] == 90)].iloc[0]
    assert int(r90_1["net_change_W"]) == -917
    assert int(r90_1["common_safe_at_12kW"]) == 1 and int(r90_1["common_safe_at_C0"]) == 0

    r94_25 = df[(df["step_W"] == 25) & (df["ceiling_A"] == 94)].iloc[0]
    assert int(r94_25["net_change_W"]) == 0 and int(r94_25["common_safe_at_C0"]) == 1

    scopes = json.loads((BASE_OUT / "summary.json").read_bytes())["stage10_baselines"]["drift"]["lin_2b_reading_scope_viol"]
    assert scopes["all_6336"] == {"composite_box": 868, "meter_noise_only": 867, "noiseless": 866}
    assert scopes["valid_bg_6334"] == {"composite_box": 866, "meter_noise_only": 865, "noiseless": 864}


def test_stage10_strong_baselines_and_exact_gain_fractions():
    """Verify exact 0->2 bit gain fractions, Linearized PF failures, Tube tightness, and 171-pair grid."""
    df = pd.read_csv(BASE_OUT / "stage10_baselines.csv")
    digest = json.loads((BASE_OUT / "summary.json").read_bytes())["stage10_baselines"]

    assert np.isclose(digest["mixed"]["comm_gain_frac_at_0p5b_pct"], 74.48, atol=0.1)
    assert np.isclose(digest["drift"]["comm_gain_frac_at_0p5b_pct"], 92.08, atol=0.1)
    assert digest["mixed"]["gridopt_minus_protocol_2b_pp"] <= 0.005
    assert digest["drift"]["gridopt_minus_protocol_2b_pp"] <= 0.025
    assert digest["mixed"]["switch_gain_at_0p5b_pp"] > 2.2
    assert digest["mixed"]["switch_gain_at_2b_pp"] > 2.7

    for kind in ("mixed", "drift"):
        sub = df[df.kind == kind].set_index("baseline")
        assert sub.loc["lin_4wire_pf_update", "exact_ac_viol"] > 400
        assert sub.loc["lin_4wire_pf_both", "exact_ac_viol"] > 500
        assert sub.loc["tube_pm1_update", "exact_ac_viol"] == 0
        assert sub.loc["tube_pm1_both", "exact_ac_viol"] == 0
        assert (sub.loc["exact_nom_ac_update", "capacity_pct"] - sub.loc["tube_pm1_update", "capacity_pct"]) < 0.45
        assert (sub.loc["exact_nom_ac_both", "capacity_pct"] - sub.loc["tube_pm1_both", "capacity_pct"]) < 0.25


def test_stage10b_equal_capacity_and_sensor_location_audit():
    """Verify equal-capacity decomposition and site-vs-root OOD voltage sensor sensitivity."""
    df_eq = pd.read_csv(BASE_OUT / "stage10b_equal_capacity.csv").set_index("strategy")
    assert df_eq.loc["frozen_2b_cap9", "capacity_pct"] > df_eq.loc["frozen_0b_u0", "capacity_pct"]
    assert df_eq.loc["frozen_2b_cap9", "valid_bg_viol"] < df_eq.loc["frozen_0b_u0", "valid_bg_viol"]
    assert df_eq.loc["frozen_2b_u1", "valid_bg_viol"] == df_eq.loc["frozen_0b_u1", "valid_bg_viol"] == 2
    assert df_eq.loc["frozen_2b_u1", "capacity_pct"] - df_eq.loc["frozen_0b_u1", "capacity_pct"] > 6.4

    df_g = pd.read_csv(BASE_OUT / "stage10b_guard_audit.csv").set_index("strategy")
    assert df_g.loc["site_global_2b", "valid_bg"] == 1
    assert df_g.loc["root_global_2b", "valid_bg"] == 12
    assert df_g.loc["site_band_2b", "valid_bg"] == 0
    assert df_g.loc["root_band_2b", "valid_bg"] == 11
    assert df_g.loc["site_band_2b_outer", "valid_bg"] == 0


def test_continuous_source_interval_contraction_and_497_paired_opendss():
    """Verify 3-budget replay, slab quantifiers, pooling ablation, 497/497 paired OpenDSS, and timing witness."""
    digest = json.loads((CONT_OUT / "summary.json").read_bytes())
    off = digest["frozen_3src_offgrid"]
    cont = digest["continuous_16slab"]

    assert off["total_centers"] == 16224
    assert off["mixed_viol"] == 242 and off["drift_viol"] == 255 and off["total_viol"] == 497
    assert off["causes"]["overvoltage"] == 488 and off["causes"]["transformer"] == 9
    assert off["by_mode"] == {"low": 9, "high": 236, "both": 252}

    assert cont["n_slabs"] == 16
    cm, cd = cont["capacities"]["mixed"], cont["capacities"]["drift"]
    assert np.isclose(cm["cap_0p5b_pct"], 90.8515, atol=0.01)
    assert np.isclose(cd["cap_0p5b_pct"], 92.6493, atol=0.01)
    assert np.isclose(cm["worst_common_0p5b_pct"], 88.7208, atol=0.01)
    assert np.isclose(cd["worst_common_0p5b_pct"], 91.0330, atol=0.01)
    assert np.isclose(cm["per_template_worst_0p5b_pct"], cm["cap_0b_pct"], atol=1e-4)
    assert np.isclose(cd["per_template_worst_0p5b_pct"], cd["cap_0b_pct"], atol=1e-4)

    for key in ("mixed_0.0", "mixed_0.5", "mixed_2.0", "drift_0.0", "drift_0.5", "drift_2.0"):
        rep = cont["dense_replay_3budgets"][key]
        assert rep["uncert_pm1"] == 0
        assert rep["nominal_over_cert"] == 0
        assert rep["endpoint_viol"] == 0

    si = cont["side_information"]
    assert np.isclose(si["pooled_mixed_0p5b_pct"], 89.6847, atol=0.01)
    assert np.isclose(si["pooled_drift_0p5b_pct"], 89.4699, atol=0.01)
    assert si["legacy_phase_ablation_max_diff_pp"] == 0.0

    p497 = cont["opendss_paired_497"]
    assert p497["n_pairs"] == 497 and p497["n_endpoint_solves"] == 994
    assert p497["new_violations"] == 0 and p497["new_refusals"] == 0
    assert p497["all_derated"] == 497 and p497["changed_phase"] == 8
    assert p497["level_transitions"] == {"9->8": 239, "10->8": 116, "10->9": 142}
    assert p497["max_err_pu"] < 1e-10 and p497["max_err_A"] < 1e-6

    w = cont["source_shift_witness"]
    assert w["mode_3src"] == "high"
    assert w["fixed_old_1p010"]["peak_v_pu"] > 1.10
    assert w["fixed_new_1p010"]["peak_v_pu"] < 1.10
    assert w["shifted_new_1p010_to_1p015"]["peak_v_pu"] > 1.10
    assert w["reread_new_1p015"]["peak_v_pu"] < 1.10


def test_dense_discrete_sampling_ablation_and_threshold_sensitivity():
    """Verify 16-point discrete controls, Rural_T60297 OpenDSS overload witness, 171-pair cuts, and Eq. (9) audit."""
    cont = json.loads((CONT_OUT / "summary.json").read_bytes())["continuous_16slab"]
    df_ab = pd.read_csv(CONT_OUT / "dense_sampling_ablation.csv").set_index("source_design")
    assert int(df_ab.loc["16_midpoints_r0", "uncert_pm1_total"]) == 92
    assert int(df_ab.loc["16_midpoints_r0", "nominal_viol_total"]) == 69
    assert int(df_ab.loc["16_endgrid_r0", "uncert_pm1_total"]) == 3
    assert int(df_ab.loc["16_endgrid_r0", "nominal_viol_total"]) == 0
    assert int(df_ab.loc["16_continuous_slabs", "uncert_pm1_total"]) == 0
    assert int(df_ab.loc["16_continuous_slabs", "nominal_viol_total"]) == 0

    ew = cont["endgrid_perturbed_witness"]
    assert ew["net"] == "Rural_T60297" and ew["group"] == 121 and ew["index"] == 141
    assert ew["endgrid_disc"]["trafo_load_pct"] > 100.0
    assert ew["continuous_slab"]["trafo_load_pct"] < 95.0

    df_th = pd.read_csv(CONT_OUT / "threshold_sensitivity.csv")
    m05 = df_th[(df_th["kind"] == "mixed") & (df_th["budget"] == 0.5)].iloc[0]
    d05 = df_th[(df_th["kind"] == "drift") & (df_th["budget"] == 0.5)].iloc[0]
    assert m05["best_pct"] > m05["ref_pct"] + 0.25
    assert d05["best_pct"] > d05["ref_pct"] + 0.30

    eq9 = cont["eq9_site_max_vs_coord_diff"]
    assert eq9["discrete_3src"] == {"mixed": 0, "drift": 3}
    assert eq9["continuous_16slab"] == {"mixed": 0, "drift": 5}


def test_eq18_corrected_square_55_and_240mm2_witness():
    """Verify corrected Eq. (18) max(1+1.5*kappa_N+h, 2h) across 55 cable/spacing pairs and 240 mm^2 witness."""
    ana = json.loads((BASE_OUT / "summary.json").read_bytes())["analytical_fourwire"]
    sc = ana["square_eq18_55_scan"]
    assert sc["total_cases"] == 55
    assert sc["old_eq18_mismatch_count"] == 5
    assert sc["corrected_eq18_max_diff"] < 1e-12

    w240 = ana["witness_240mm2_4mOhm"]
    assert np.isclose(w240["gamma_eq18_corr"], w240["gamma_eq17"], atol=1e-9)
    assert w240["spread_old_mpu"] < 4.0 < w240["spread_eq17_mpu"]
    assert np.isclose(w240["spread_ac_mpu"], w240["spread_eq17_mpu"], atol=0.01)


def test_stage10b_meter_scope_and_T60264_opendss_witness():
    """Verify Table VII composite-box vs meter-only reading scope and reachable OpenDSS overload witness."""
    ms = json.loads((BASE_OUT / "summary.json").read_bytes())["stage10b_meter_scope_and_witness"]
    rs = ms["reading_scope_6336"]
    assert rs["frozen_both_2b"]["composite_box"] == {"expired": 142, "ac": 128, "valid": 126}
    assert rs["frozen_both_2b"]["meter_only"] == {"expired": 141, "ac": 127, "valid": 125}
    assert rs["global_ood_vi_2"]["composite_box"] == {"expired": 2, "ac": 2, "valid": 1}
    assert rs["global_ood_vi_2"]["meter_only"] == {"expired": 1, "ac": 1, "valid": 0}
    assert rs["band_ood_vi_2"]["composite_box"] == rs["band_ood_vi_2"]["meter_only"] == {"expired": 1, "ac": 1, "valid": 0}

    wt = ms["reachable_witness_T60264"]
    assert wt["nominal_1p000"]["global"]["level"] == 9 and wt["nominal_1p000"]["global"]["trafo_load_pct"] < 100.0
    assert wt["perturbed_0p993"]["global"]["level"] == 10 and wt["perturbed_0p993"]["global"]["trafo_load_pct"] > 100.0
    assert wt["perturbed_0p993"]["band"]["level"] == 8 and wt["perturbed_0p993"]["band"]["trafo_load_pct"] < 90.0


def test_per_feeder_16slab_breakdown():
    """Verify 28-feeder (12 mixed + 16 drift) per-feeder 16-slab 0.5-bit capacity distribution."""
    df_f = pd.read_csv(CONT_OUT / "per_feeder_16slab.csv")
    pf = json.loads((CONT_OUT / "summary.json").read_bytes())["continuous_16slab"]["per_feeder_0p5b"]
    assert len(df_f) == 28
    assert pf["mixed"]["n_feeders"] == 12 and pf["drift"]["n_feeders"] == 16
    assert np.isclose(pf["mixed"]["median_cap_0p5b_pct"], 92.4585, atol=0.01)
    assert np.isclose(pf["mixed"]["min_cap_0p5b_pct"], 82.9289, atol=0.01)
    assert np.isclose(pf["mixed"]["max_cap_0p5b_pct"], 100.0, atol=0.01)
    assert pf["mixed"]["n_below_90pct"] == 3
    assert np.isclose(pf["drift"]["median_cap_0p5b_pct"], 91.5039, atol=0.01)
    assert np.isclose(pf["drift"]["min_cap_0p5b_pct"], 82.4988, atol=0.01)
    assert np.isclose(pf["drift"]["max_cap_0p5b_pct"], 99.5275, atol=0.01)
    assert pf["drift"]["n_below_90pct"] == 5
    assert pf["total_feeders_gained_over_0b"] == 21
    assert np.isclose(pf["top2_offgrid_center_share_pct"], 12.80, atol=0.05)
    assert np.isclose(pf["top2_offgrid_viol_share_pct"], 89.94, atol=0.05)


def test_two_bus_precision_and_multibus_upsizing_audit():
    """Verify two-bus precision x bit-budget contrast, 176-group multi-bus upsizing, and g73 narrow drop witness."""
    s = json.loads((BASE_OUT / "multibus_upsizing_summary.json").read_bytes())
    tb = s["two_bus_precision"]
    assert np.isclose(tb["baseline_C0_kW"], 14.475, atol=1e-6)
    assert np.isclose(tb["min_pair_dist_mpu"], 3.690930, atol=1e-4)
    assert np.isclose(tb["crit_eps_mpu"], 1.845465, atol=1e-4)
    assert tb["cross_section_12_const75_drops"] == 5
    assert tb["cross_section_12_rated_drops"] == 0

    df_2b = pd.read_csv(BASE_OUT / "two_bus_precision_bits.csv")
    r185 = df_2b[df_2b["eps_mpu"] == 1.85].iloc[0]
    r184 = df_2b[df_2b["eps_mpu"] == 1.84].iloc[0]
    assert r185["cap_2b_kW"] == 10.2 and r185["retains_C0"] == 0
    assert r184["cap_1b_kW"] == 10.2 and r184["cap_2b_kW"] == 14.8 and r184["retains_C0"] == 1

    el = s["multibus_eligibility"]
    assert el["eligible_groups"] == 176 and el["eligible_feeders"] == 18 and el["eligible_centers"] == 3186
    assert s["multibus_100pct_1pp"] == {
        "rise": 24, "same": 152, "drop": 0, "n_pos_old": 175,
        "fixed_phase_0b": 174, "need_1b": 1, "impossible": 0,
    }
    assert s["multibus_120pct_1pp"] == {
        "rise": 45, "same": 131, "drop": 0, "n_pos_old": 175,
        "fixed_phase_0b": 173, "need_1b": 2, "impossible": 0,
    }

    g73 = s["g73_refinement"]
    assert g73["at_1pp_old_4read_pct"] == 79 and g73["at_1pp_new_fixed_pct"] == 78 and g73["at_1pp_new_4read_pct"] == 79
    assert np.isclose(g73["full_before_pct"], 80.007, atol=0.002)
    assert np.isclose(g73["full_after_pct"], 80.148, atol=0.002)
    assert np.isclose(g73["eps_0p572_before_pct"], 80.007, atol=0.002)
    assert np.isclose(g73["eps_0p572_after_pct"], 79.869, atol=0.002)
    assert np.isclose(g73["eps_1p000_before_pct"], 79.724, atol=0.002)
    assert np.isclose(g73["eps_1p000_after_pct"], 79.869, atol=0.002)
    iv0 = g73["drop_intervals"][0]
    assert np.isclose(iv0["lo_mpu"], 0.5718098, atol=1e-5)
    assert np.isclose(iv0["hi_mpu"], 0.5722574, atol=1e-5)
    assert np.isclose(iv0["drop_pp"], -0.138, atol=0.003)
