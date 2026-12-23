"""Render updated paper/figures/fig1_carson_paradox.png aligned with exact nonlinear AC curves:
- Panel (a): plots governing conflict-set separation metric for each group
  (triple max spread for Group I crossing 4.00 mpu at 8.58 mOhm AC / 8.61 mOhm analytical;
   minimum pair-(A,C) separation for Group II crossing 4.00 mpu at 17.31 mOhm AC / 17.36 mOhm analytical,
   with dashed reference for Group II triple-overlap max spread at 17.18 mOhm AC / 17.23 mOhm analytical).
- Panel (b): 25 W grid-verified voltage-sensed capacity across 5 physics modes.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gridlimits import E, EMF
from gridlimits.physics import TABLE, carson
from evals.fidelity.study import ROOT
from evals.min_information.exact import states

OUT_PNG = ROOT / "paper" / "figures" / "fig1_carson_paradox.png"
STAGE01_CSV = ROOT / "evidence" / "stage01.csv"


def pair_spread_curves(group: str, r_vals: np.ndarray, use_carson: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return (max_pair_spread_mpu, min_pair_spread_mpu) across the 3 cyclic states."""
    emf = EMF / E * 230.0
    p = states(group)
    t_mat = np.vstack((np.eye(3), -np.ones(3)))
    r_ref = TABLE[10][0]
    z_unit = (t_mat.T @ carson(r_ref, 10, spacing=0.30) @ t_mat) / r_ref
    max_out, min_out = [], []
    for r in r_vals:
        z = z_unit * r if use_carson else np.eye(3) * (r + 0.4j * r)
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
        max_out.append(max(dists))
        min_out.append(min(dists))
    return np.array(max_out), np.array(min_out)


def main():
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=220, facecolor="#ffffff")

    r_vals = np.linspace(0.005, 0.060, 140)
    r_mohm = r_vals * 1000.0
    g1_orig, _ = pair_spread_curves("I", r_vals, False)
    g1_cars_max, _ = pair_spread_curves("I", r_vals, True)
    g2_orig, _ = pair_spread_curves("II", r_vals, False)
    g2_cars_max, g2_cars_min = pair_spread_curves("II", r_vals, True)

    ax1.axhspan(0, 4.0, color="#fef2f2", alpha=0.85, zorder=0)
    ax1.axhline(4.0, color="#334155", linestyle=":", lw=1.35, zorder=1)
    ax1.axvline(10.0, color="#94a3b8", linestyle="-.", lw=1.0, zorder=1)
    ax1.axvline(50.0, color="#94a3b8", linestyle="-.", lw=1.0, zorder=1)

    ax1.plot(r_mohm, g1_orig, "--", color="#94a3b8", lw=1.6, label="Group I (ideal neutral)")
    ax1.plot(r_mohm, g1_cars_max, "-", color="#0f766e", lw=2.3, label="Group I (4-wire, triple max)")
    ax1.plot(r_mohm, g2_orig, "--", color="#f59e0b", lw=1.6, label="Group II (ideal neutral)")
    ax1.plot(r_mohm, g2_cars_min, "-", color="#b91c1c", lw=2.3, label="Group II (4-wire, min pair $(A,C)$)")
    ax1.plot(r_mohm, g2_cars_max, ":", color="#dc2626", lw=1.4, label="Group II (4-wire, triple max)")

    # Highlight exact nonlinear AC points at R=10 mOhm and exact AC task crossings
    sp1_10 = float(pair_spread_curves("I", np.array([0.01]), True)[0][0])
    sp2_10_min = float(pair_spread_curves("II", np.array([0.01]), True)[1][0])
    ax1.scatter([10.0, 10.0], [sp1_10, sp2_10_min], color=["#0f766e", "#b91c1c"], s=42, zorder=5, edgecolors="#1e293b", lw=0.8)
    ax1.scatter([8.58, 17.31], [4.0, 4.0], color=["#0f766e", "#b91c1c"], marker="d", s=34, zorder=5)

    ax1.annotate(
        "Group I escapes blind zone\n(4.67 vs 1.74 mpu, $\\gamma_{4w}=2.67$)\nAC $R_{\\mathrm{task}}^{\\mathrm{I}}=8.58\\,\\mathrm{m}\\Omega$ (1st-order 8.61)",
        xy=(10.0, sp1_10), xytext=(11.5, 16.5),
        fontsize=7.8, fontweight="bold", color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", alpha=0.88, edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.1),
    )
    ax1.annotate(
        "Group II blind (min pair 2.31 < 4.00 mpu)\nAC $R_{\\mathrm{task}}^{\\mathrm{II}}=17.31\\,\\mathrm{m}\\Omega$ (1st-order 17.36)",
        xy=(10.0, sp2_10_min), xytext=(24.5, 0.55),
        fontsize=7.6, fontweight="bold", color="#b91c1c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef2f2", alpha=0.92, edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.1),
    )
    ax1.text(31.5, 4.35, "Floor $2\\varepsilon = 4.0$ mpu", ha="left", va="bottom", fontsize=7.9, color="#334155")

    ax1.set_title("(a) Conflict-set separation & exact AC task cutoffs", fontsize=10.8, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_xlabel("Phase resistance $R$ (m$\\Omega$)", fontsize=9.5, color="#334155")
    ax1.set_ylabel("Governing state-pair voltage distance ($\\times 10^{-3}$ pu)", fontsize=9.0, color="#334155")
    ax1.set_xlim(5, 60)
    ax1.set_ylim(0, 30)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=False, fontsize=7.6)

    # Panel (b): Capacity across 5 physics modes
    df = pd.read_csv(STAGE01_CSV)
    modes = ["original", "coupled", "rated", "low", "high"]
    labels = ["Original\n(ideal N)", "Carson\ncoupled", "Carson\nrated", "Rated\n0.98 pu", "Rated\n1.02 pu"]
    g1_01 = [df[(df.group == "I") & (df["mode"] == m) & (df.R == 0.01)]["voltage_W"].iloc[0] / 1000.0 for m in modes]
    g2_05 = [df[(df.group == "II") & (df["mode"] == m) & (df.R == 0.05)]["voltage_W"].iloc[0] / 1000.0 for m in modes]
    g2_01 = [df[(df.group == "II") & (df["mode"] == m) & (df.R == 0.01)]["voltage_W"].iloc[0] / 1000.0 for m in modes]

    x = np.arange(len(modes))
    w = 0.25
    ax2.bar(x - w, g1_01, w, color="#0f766e", label="Group I, $R=0.01\\,\\Omega$")
    ax2.bar(x,     g2_05, w, color="#64748b", label="Group II, $R=0.05\\,\\Omega$")
    ax2.bar(x + w, g2_01, w, color="#b91c1c", label="Group II, $R=0.01\\,\\Omega$")

    ax2.annotate(
        "Group I\nrecovers", xy=(1 - w, g1_01[1]), xytext=(0.05, 19.0),
        fontsize=8.6, fontweight="bold", color="#0f766e", ha="center",
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.1),
    )
    ax2.annotate(
        "$-$29.2% collapse\n(14.48 to 10.25 kW)", xy=(2 + w, g2_01[2]), xytext=(3.15, 18.6),
        fontsize=8.6, fontweight="bold", color="#b91c1c", ha="center",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.1, connectionstyle="arc3,rad=0.18"),
    )

    ax2.set_title("(b) Capacity at low $R$ across physics modes", fontsize=10.8, fontweight="bold", color="#0f172a", pad=10)
    ax2.set_ylabel("Voltage-sensed capacity (kW)", fontsize=9.5, color="#334155")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.7)
    ax2.set_ylim(0, 23.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper center", ncol=3, frameon=False, fontsize=8.0, bbox_to_anchor=(0.5, 1.01))

    fig.tight_layout(pad=1.4)
    fig.savefig(OUT_PNG, facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved updated {OUT_PNG}")


if __name__ == "__main__":
    main()
