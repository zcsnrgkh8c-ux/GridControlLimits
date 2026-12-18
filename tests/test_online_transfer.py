"""Tests for Stage 10b blind cross-window diagnosis, zero-leakage online OOD control, and OpenDSS audit."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from evals.safe_control.online import (
    EVIDENCE,
    I_ERR,
    V_ERR,
    evaluate_center_two_sided,
)

ROOT = Path(__file__).resolve().parents[1]


def test_two_sided_noise_monotonicity_and_zero_violation_abstain():
    """Verify strict two-sided adversarial noise bounds: ood_g <= ood_p and worst_cap <= best_cap."""
    env = {
        "g_vmin": np.array([0.96, 0.96, 0.96]),
        "g_vmax": np.array([1.03, 1.03, 1.03]),
        "g_imax": np.array([50.0, 50.0, 50.0]),
        "b_vmin": {1: np.array([0.97, 0.97, 0.97])},
        "b_vmax": {1: np.array([1.02, 1.02, 1.02])},
        "b_imax": {1: np.array([45.0, 45.0, 45.0])},
    }
    dec = {(0, 1): (0, 10), (1, 1): (1, 10)}
    # Center whose true current is 45.5 A (within +-1 A of 45 A boundary -> possible OOD, not guaranteed OOD)
    r_ambig = {
        "base": [0], "lo": 0.995, "hi": 1.005,
        "levels": [9, 10], "W": 10000.0, "pre_cert": True,
    }
    sv = np.array([0.99, 0.99, 0.99])
    ri_ambig = np.array([45.5, 40.0, 40.0])
    res_ambig = evaluate_center_two_sided(
        r_ambig, sv, ri_ambig, 100.0, [9, 10], dec, "both", env,
        band_box=True, use_v=True, use_i=True, backoff=1, pre_limit=True,
    )
    assert res_ambig["ood_g"] is False
    assert res_ambig["ood_p"] is True
    assert res_ambig["served_worst_mW"] < res_ambig["served_best_mW"]
    assert res_ambig["expired"] is True  # inward noise prevents OOD -> catches exposure honestly

    # Center clearly outside envelope (47.0 A -> 47.0 - 1.0 > 45.0 -> guaranteed OOD!)
    ri_clear = np.array([47.0, 40.0, 40.0])
    res_clear = evaluate_center_two_sided(
        r_ambig, sv, ri_clear, 100.0, [9, 10], dec, "both", env,
        band_box=True, use_v=True, use_i=True, backoff=1, pre_limit=True,
    )
    assert res_clear["ood_g"] is True and res_clear["ood_p"] is True
    assert res_clear["expired"] is False
    assert res_clear["exact_viol"] is False

    # Abstain on guaranteed OOD always yields level 0 and zero violation even when cert=0
    r_bg_bad = {
        "base": [0], "lo": 0.995, "hi": 1.005,
        "levels": [0, 0], "W": 10000.0, "pre_cert": False,
    }
    res_abs = evaluate_center_two_sided(
        r_bg_bad, sv, ri_clear, 100.0, [0, 0], dec, "both", env,
        band_box=True, use_v=True, use_i=True, abstain_on_ood=True, pre_limit=True,
    )
    assert res_abs["expired"] is False and res_abs["exact_viol"] is False
    assert res_abs["refused_worst"] is True


def test_online_evidence_matches_transfer_csv_and_opendss_audit():
    """Verify Stage 10b evidence artifacts align exactly with Stage 10 transfer.csv and OpenDSS."""
    transfer = pd.read_csv(EVIDENCE / "transfer.csv")
    summary = pd.read_csv(EVIDENCE / "online_summary.csv").set_index("strategy")
    diag = pd.read_csv(EVIDENCE / "online_diagnosis.csv")
    audit = json.loads((EVIDENCE / "online_audit.json").read_bytes())
    dss = pd.read_csv(EVIDENCE / "online_dss.csv")

    # Exact parity with original Stage 10 transfer counts (142 for both, 38 for update)
    orig_both_exp = int(transfer.loc[transfer["mode"] == "both", "expired"].sum())
    orig_upd_exp = int(transfer.loc[transfer["mode"] == "update", "expired"].sum())
    assert orig_both_exp == 142
    assert orig_upd_exp == 38
    assert int(summary.loc["frozen_both_2b", "expired"]) == orig_both_exp
    assert int(summary.loc["frozen_update_0b", "expired"]) == orig_upd_exp
    assert len(diag[diag["strategy"] == "frozen_both_2b"]) == 142
    assert len(diag[diag["strategy"] == "frozen_update_0b"]) == 38

    # Key verified scientific findings:
    # 1. Most frozen 2-bit expirations are real physical violations (128 / 142)
    assert int(summary.loc["frozen_both_2b", "exact_viol"]) == 128
    # 2. Root current OOD eliminates 100% of Urban failures (0 Urban exact violations)
    assert int(summary.loc["band_ood_i_1", "exact_viol_urban"]) == 0
    # 3. Global OOD(V+I) dominates Uniform backoff at comparable safety (>+6 pp at -1, >+13 pp at -2)
    assert summary.loc["global_ood_vi_1", "worst_capacity"] > summary.loc["uniform_backoff_1", "worst_capacity"] + 0.06
    assert summary.loc["global_ood_vi_2", "worst_capacity"] > summary.loc["uniform_backoff_2", "worst_capacity"] + 0.13
    # 4. Band OOD(V+I) -2 reaches 0 violations on all 6,334 valid-background centers
    assert int(summary.loc["band_ood_vi_2", "exact_viol_valid_bg"]) == 0
    # 5. Band OOD(V+I) abstain reaches 0 violations across all 6,336 centers (including background-violated hours)
    assert int(summary.loc["band_ood_vi_abstain", "exact_viol"]) == 0

    # Two-sided noise invariants hold across every strategy row
    for _, row in summary.iterrows():
        assert row["ood_guaranteed"] <= row["ood_possible"]
        assert row["worst_capacity"] <= row["best_capacity"] + 1e-12
        assert row["exact_viol"] <= row["expired"]

    # Independent 4x4 Carson OpenDSS checks pass to <1e-7 pu and <1e-4 A
    assert audit["opendss_checks"] == len(dss) and len(dss) >= 40
    assert audit["opendss_max_pu"] < 1e-7
    assert audit["opendss_max_A"] < 1e-4
    # Every positive-power OOD-mitigated OpenDSS endpoint restores strictly positive physical margin
    mitigated = dss[dss["role"] == "ood_mitigated"]
    mitigated_pos = mitigated[mitigated["level"] > 0]
    assert len(mitigated_pos) >= 20 and (mitigated_pos["margin"] > 0).all()
    # Frozen baseline endpoints verified to contain genuine physical violations (margin < 0)
    frozen = dss[dss["role"] == "frozen_both"]
    assert (frozen["margin"] < 0).all()
