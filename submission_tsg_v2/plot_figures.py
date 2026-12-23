"""Generate four 1:1 physical-width (7.16 in) IEEE TSG publication figures.

Strict adherence to IEEE Preset B (Times/STIX serif, closed 4-sided black box,
inward ticks on all 4 sides, Navy/Crimson/Teal/Amber high-contrast palette,
TrueType embedded vector fonts, printed font size >= 8.0 pt everywhere,
bar-chart subplot share <= 25%).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gridlimits import E, EMF
from gridlimits.physics import TABLE, carson
from evals.min_information.exact import states

OUT_DIR = ROOT / "submission_tsg_v2" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IEEE_PALETTE = {
    "navy":    "#003F7F",
    "crimson": "#B22222",
    "teal":    "#0B7A75",
    "amber":   "#C87D0A",
    "slate":   "#4A5D70",
    "gray":    "#6C757D",
    "light_b": "#E4EEF8",
    "light_r": "#FBEAEA",
    "light_t": "#E2F2F0",
    "light_a": "#FDF3E1",
    "light_g": "#F2F4F6",
}


def apply_ieee_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "black",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": True,
        "grid.color": "#CCCCCC",
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })


def _box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec="#003F7F", lw=0.9, title_color="#003F7F", fontsize=8.0):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=8.0, color="#1A1A1A", zorder=4, linespacing=1.18)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)


def _arrow(ax, x0, y0, x1, y1, color="#222222", lw=1.0, style="-|>", ls="-"):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=style, mutation_scale=9.5,
        color=color, linewidth=lw, linestyle=ls, zorder=5,
    )
    ax.add_patch(arr)


def _save(fig, name: str) -> None:
    fig.savefig(OUT_DIR / name)
    plt.close(fig)
    print(f"Saved {name}")


def plot_fig1_framework() -> None:
    """Fig. 1: Conceptual mechanism & offline/online architecture (1:1 7.16 in)."""
    fig, ax = plt.subplots(figsize=(7.16, 2.55))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Outer lane containers
    # Left panel: (a) Four-Wire Reading-Box Conflict Physics
    p_left = FancyBboxPatch(
        (0.005, 0.02), 0.395, 0.94,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#FAFBFD", edgecolor="#4A5D70", linewidth=0.85, zorder=1,
    )
    ax.add_patch(p_left)
    ax.text(0.202, 0.92, "(a) Four-Wire Reading-Box Conflict (Q1)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#003F7F", zorder=4)

    # Top schematic inside left lane: 4-wire feeder -> Carson loop
    _box(ax, 0.022, 0.70, 0.145, 0.16, "Substation", r"$\alpha E,\; I_N\!=\!-\Sigma I_p$",
         fc=IEEE_PALETTE["light_b"], ec=IEEE_PALETTE["navy"])
    _box(ax, 0.225, 0.70, 0.160, 0.16, "4-Wire Feeder", r"$Z_{\mathrm{loop}}\!=\!B^\top Z^{\mathrm{prim}}B$",
         fc="#FFFFFF", ec=IEEE_PALETTE["slate"], title_color="#222222")
    _arrow(ax, 0.167, 0.78, 0.225, 0.78, color=IEEE_PALETTE["navy"])

    # Bottom visual inside left lane: Separated vs Overlapping reading boxes
    # High R sub-box
    ax.add_patch(Rectangle((0.024, 0.09), 0.170, 0.49, facecolor="#FFFFFF", edgecolor="#888888", lw=0.7, zorder=2))
    ax.text(0.109, 0.54, r"High $R$ ($R > R_{\mathrm{task}}$)", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=IEEE_PALETTE["teal"], zorder=4)
    # Two separated reading boxes
    ax.add_patch(Rectangle((0.040, 0.20), 0.055, 0.16, facecolor=IEEE_PALETTE["light_b"],
                           edgecolor=IEEE_PALETTE["navy"], lw=1.0, zorder=3))
    ax.add_patch(Rectangle((0.122, 0.31), 0.055, 0.16, facecolor=IEEE_PALETTE["light_t"],
                           edgecolor=IEEE_PALETTE["teal"], lw=1.0, zorder=3))
    ax.plot([0.0675], [0.28], "o", color=IEEE_PALETTE["navy"], ms=3.5, zorder=4)
    ax.plot([0.1495], [0.39], "o", color=IEEE_PALETTE["teal"], ms=3.5, zorder=4)
    ax.text(0.067, 0.23, r"$Y_s$", ha="center", va="center", fontsize=8.0, color=IEEE_PALETTE["navy"], zorder=5)
    ax.text(0.150, 0.34, r"$Y_u$", ha="center", va="center", fontsize=8.0, color=IEEE_PALETTE["teal"], zorder=5)
    ax.text(0.109, 0.14, "Separable (1-2 bits)", ha="center", va="center",
            fontsize=8.0, color=IEEE_PALETTE["teal"], zorder=4)

    # Low R sub-box
    ax.add_patch(Rectangle((0.214, 0.09), 0.170, 0.49, facecolor="#FFFFFF", edgecolor="#888888", lw=0.7, zorder=2))
    ax.text(0.299, 0.54, r"Low $R$ (Reinforced)", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=IEEE_PALETTE["crimson"], zorder=4)
    # Two overlapping reading boxes
    ax.add_patch(Rectangle((0.238, 0.22), 0.072, 0.18, facecolor=IEEE_PALETTE["light_b"],
                           edgecolor=IEEE_PALETTE["navy"], lw=1.0, alpha=0.85, zorder=3))
    ax.add_patch(Rectangle((0.282, 0.29), 0.072, 0.18, facecolor=IEEE_PALETTE["light_r"],
                           edgecolor=IEEE_PALETTE["crimson"], lw=1.0, alpha=0.75, zorder=3))
    ax.add_patch(Rectangle((0.282, 0.29), 0.028, 0.11, facecolor="#E89999",
                           edgecolor=IEEE_PALETTE["crimson"], lw=0.8, hatch="////", zorder=4))
    ax.text(0.299, 0.14, r"Overlap $\Rightarrow C_1 < C_0$", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=IEEE_PALETTE["crimson"], zorder=4)

    # Arrow from feeder down to boxes
    _arrow(ax, 0.305, 0.70, 0.305, 0.585, color=IEEE_PALETTE["crimson"])
    _arrow(ax, 0.255, 0.70, 0.109, 0.585, color=IEEE_PALETTE["teal"])
    ax.text(0.352, 0.642, r"$\Delta y \propto \gamma_{\mathrm{4w}} R$",
            ha="center", va="center", fontsize=8.0, color="#222222", zorder=5)

    # Right panel: (b) Unified Offline Certification & Online Low-Bit Loop (Q2)
    p_right = FancyBboxPatch(
        (0.415, 0.02), 0.580, 0.94,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#FAFBFD", edgecolor="#4A5D70", linewidth=0.85, zorder=1,
    )
    ax.add_patch(p_right)
    ax.text(0.705, 0.92, "(b) Offline Certification & Online Low-Bit Control Loop (Q2)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#003F7F", zorder=4)

    # Offline horizontal band
    ax.add_patch(FancyBboxPatch(
        (0.428, 0.545), 0.554, 0.325,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor="#F2F6FA", edgecolor=IEEE_PALETTE["navy"], linewidth=0.75, linestyle="--", zorder=2,
    ))
    ax.text(0.440, 0.845, "OFFLINE DESIGN (per feeder group g)", ha="left", va="center",
            fontsize=8.0, fontweight="bold", color=IEEE_PALETTE["navy"], zorder=4)

    _box(ax, 0.438, 0.575, 0.156, 0.225, "Uncertainty Set",
         "16 source slabs\n" + r"$\pm 1\%$ load disks",
         fc="#FFFFFF", ec=IEEE_PALETTE["navy"])
    _box(ax, 0.620, 0.575, 0.168, 0.225, "Contraction Tube",
         "Thm. 1 ramp ladder\n" + r"$c(s,a),\; Y_s^{\mathrm{box}}$",
         fc=IEEE_PALETTE["light_b"], ec=IEEE_PALETTE["navy"])
    _box(ax, 0.814, 0.575, 0.158, 0.225, "Exact DP (Prop. 2)",
         r"Format $j_g \in \{0..3\}$" + "\nlookup table",
         fc=IEEE_PALETTE["light_t"], ec=IEEE_PALETTE["teal"], title_color=IEEE_PALETTE["teal"])
    _arrow(ax, 0.594, 0.688, 0.620, 0.688, color=IEEE_PALETTE["navy"])
    _arrow(ax, 0.788, 0.688, 0.814, 0.688, color=IEEE_PALETTE["teal"])

    # Online horizontal band
    ax.add_patch(FancyBboxPatch(
        (0.428, 0.055), 0.554, 0.365,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor="#FDF8F2", edgecolor=IEEE_PALETTE["amber"], linewidth=0.75, zorder=2,
    ))
    ax.text(0.440, 0.392, "ONLINE ONE-SHOT ACTUATION (sub-ms lookup)", ha="left", va="center",
            fontsize=8.0, fontweight="bold", color=IEEE_PALETTE["amber"], zorder=4)

    _box(ax, 0.438, 0.088, 0.142, 0.252, "Root Meter",
         r"$V_{0,A}$ thresholds" + "\n0.99 / 1.01 pu",
         fc="#FFFFFF", ec=IEEE_PALETTE["amber"], title_color=IEEE_PALETTE["amber"])
    _box(ax, 0.642, 0.088, 0.148, 0.252, "Local Decoder",
         r"Side info $(g, a_0)$" + "\n" + r"$+ b_{j_g}$ bits",
         fc="#FFFFFF", ec=IEEE_PALETTE["navy"])
    _box(ax, 0.822, 0.088, 0.150, 0.252, "OOD Guard &",
         "Switch / Ramp\n" + r"$(a^\star, \ell^\star)$",
         fc=IEEE_PALETTE["light_r"], ec=IEEE_PALETTE["crimson"], title_color=IEEE_PALETTE["crimson"])

    _arrow(ax, 0.580, 0.214, 0.642, 0.214, color=IEEE_PALETTE["amber"], lw=1.2)
    ax.text(0.611, 0.295, "0-2\nbits", ha="center", va="center", fontsize=8.0,
            fontweight="bold", color=IEEE_PALETTE["amber"], zorder=5)
    _arrow(ax, 0.790, 0.214, 0.822, 0.214, color=IEEE_PALETTE["navy"], lw=1.1)

    # Vertical provisioning arrows from Offline DP -> Online Root Meter & Decoder
    _arrow(ax, 0.893, 0.575, 0.893, 0.460, color=IEEE_PALETTE["teal"], lw=0.95, style="-")
    _arrow(ax, 0.893, 0.460, 0.509, 0.460, color=IEEE_PALETTE["teal"], lw=0.95, style="-")
    _arrow(ax, 0.509, 0.460, 0.509, 0.340, color=IEEE_PALETTE["teal"], lw=0.95)
    _arrow(ax, 0.716, 0.460, 0.716, 0.340, color=IEEE_PALETTE["teal"], lw=0.95)
    ax.text(0.658, 0.502, "Offline provisioning (mask & lookup table; zero per-request bits)",
            ha="center", va="center", fontsize=8.0, style="italic", color=IEEE_PALETTE["teal"], zorder=5)

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    _save(fig, "fig1_framework.pdf")


def _pair_spread_curves(group: str, r_vals: np.ndarray, use_carson: bool) -> tuple[np.ndarray, np.ndarray]:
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


def plot_fig2_carson_conflict() -> None:
    """Fig. 2: Two-bus Carson separation & fixed-length upsizing ceiling boundary (0 bars, 1:1 7.16 in)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.38))

    # --- Panel (a): Exact nonlinear AC pair separation vs phase resistance R ---
    r_vals = np.linspace(0.005, 0.060, 140)
    r_mohm = r_vals * 1000.0
    g1_orig, _ = _pair_spread_curves("I", r_vals, False)
    g1_cars_max, _ = _pair_spread_curves("I", r_vals, True)
    g2_orig, _ = _pair_spread_curves("II", r_vals, False)
    g2_cars_max, g2_cars_min = _pair_spread_curves("II", r_vals, True)

    ax1.axhspan(0, 4.0, color=IEEE_PALETTE["light_r"], alpha=0.85, zorder=0)
    ax1.axhline(4.0, color="#222222", linestyle=":", lw=1.1, zorder=1)
    ax1.axvline(10.0, color="#888888", linestyle="-.", lw=0.75, zorder=1)
    ax1.axvline(50.0, color="#888888", linestyle="-.", lw=0.75, zorder=1)

    ax1.plot(r_mohm, g1_cars_max, "-", color=IEEE_PALETTE["navy"], lw=1.8, label="Grp I (4-wire, triple)")
    ax1.plot(r_mohm, g1_orig, "--", color=IEEE_PALETTE["slate"], lw=1.2, label="Grp I (ideal neutral)")
    ax1.plot(r_mohm, g2_cars_min, "-", color=IEEE_PALETTE["crimson"], lw=1.8, label="Grp II (4-wire, min pair)")
    ax1.plot(r_mohm, g2_cars_max, ":", color=IEEE_PALETTE["crimson"], lw=1.1, label="Grp II (4-wire, triple)")
    ax1.plot(r_mohm, g2_orig, "-.", color=IEEE_PALETTE["amber"], lw=1.2, label="Grp II (ideal neutral)")

    sp1_10 = float(_pair_spread_curves("I", np.array([0.01]), True)[0][0])
    sp2_10 = float(_pair_spread_curves("II", np.array([0.01]), True)[1][0])
    ax1.scatter([10.0, 10.0], [sp1_10, sp2_10],
                color=[IEEE_PALETTE["navy"], IEEE_PALETTE["crimson"]],
                s=28, zorder=5, edgecolors="black", linewidths=0.7)
    ax1.scatter([8.58, 17.31], [4.0, 4.0],
                color=[IEEE_PALETTE["navy"], IEEE_PALETTE["crimson"]],
                marker="D", s=26, zorder=5, edgecolors="black", linewidths=0.6)

    ax1.annotate(
        r"$R_{\mathrm{task}}^{\mathrm{I}}\!=\!8.58\,\mathrm{m}\Omega$",
        xy=(10.0, sp1_10), xytext=(11.0, 14.3),
        fontsize=8.0, color=IEEE_PALETTE["navy"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=IEEE_PALETTE["navy"], lw=0.9),
    )
    ax1.annotate(
        r"$R_{\mathrm{task}}^{\mathrm{II}}\!=\!17.31\,\mathrm{m}\Omega$",
        xy=(17.31, 4.0), xytext=(28.5, 0.75),
        fontsize=8.0, color=IEEE_PALETTE["crimson"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=IEEE_PALETTE["crimson"], lw=0.9),
    )
    ax1.text(35.0, 4.55, r"Floor $2\varepsilon\!=\!4.0$ mpu", fontsize=8.0, color="#222222")

    ax1.set_title("(a) Conflict-set separation vs. phase resistance", fontsize=9.0, pad=5)
    ax1.set_xlabel(r"Phase resistance $R$ (m$\Omega$)", fontsize=8.5)
    ax1.set_ylabel(r"State-pair distance ($\times 10^{-3}$ pu)", fontsize=8.5)
    ax1.set_xlim(5, 60)
    ax1.set_ylim(0, 30)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="#BBBBBB", fontsize=8.0, handlelength=1.8, borderpad=0.35, labelspacing=0.22)

    # --- Panel (b): Fixed-length 35 mm2 upsizing vs current ceiling (Corollary 1 boundary) ---
    df_up = pd.read_csv(ROOT / "outputs" / "baselines" / "upsizing_counterexample.csv")
    df25 = df_up[df_up["step_W"] == 25].sort_values("ceiling_A")
    ceils = df25["ceiling_A"].to_numpy()
    full_kw = df25["full_W"].to_numpy() / 1000.0
    sens_kw = df25["sensed_C1_W"].to_numpy() / 1000.0
    c0_kw = 14.475

    ax2.axvspan(75, 94, color=IEEE_PALETTE["light_r"], alpha=0.75, zorder=0)
    ax2.axhline(c0_kw, color=IEEE_PALETTE["teal"], linestyle="--", lw=1.2,
                label=r"Pre-upgrade $C_0$ ($10\,\mathrm{mm}^2$, 75 A)")
    ax2.plot(ceils, full_kw, "--s", color=IEEE_PALETTE["slate"], lw=1.4, ms=4.2,
             label=r"Full-info $C_{\mathrm{full},1}$ ($35\,\mathrm{mm}^2$)")
    ax2.plot(ceils, sens_kw, "-o", color=IEEE_PALETTE["crimson"], lw=1.8, ms=4.6,
             label=r"Sensed $C_1$ ($\varepsilon\!=\!2.0$ mpu)")
    # Highlight precision recovery point at 75 A (eps = 1.84 mpu, 2 bits -> 14.80 kW)
    ax2.scatter([75.0], [14.80], marker="*", s=85, color=IEEE_PALETTE["navy"],
                edgecolors="black", linewidths=0.6, zorder=6,
                label=r"$\varepsilon\!=\!1.84$ mpu, 2 bit (14.80 kW)")

    ax2.axvline(94.0, color=IEEE_PALETTE["crimson"], linestyle=":", lw=1.0, zorder=1)
    ax2.annotate(
        "90 A: $-0.90$ kW\n(12 kW safe, $C_0$ conflict)",
        xy=(90.0, 13.575), xytext=(101.0, 9.5),
        fontsize=8.0, color=IEEE_PALETTE["crimson"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=IEEE_PALETTE["crimson"], lw=0.9),
    )
    ax2.text(84.5, 22.8, r"$C_1 < C_0$" + "\ndrop zone", ha="center", va="top",
             fontsize=8.0, color=IEEE_PALETTE["crimson"], fontweight="bold")

    ax2.set_title(r"(b) Fixed-length $35\,\mathrm{mm}^2$ upsizing (Grp II)", fontsize=9.0, pad=5)
    ax2.set_xlabel("External current ceiling (A)", fontsize=8.5)
    ax2.set_ylabel("Guaranteed capacity (kW)", fontsize=8.5)
    ax2.set_xlim(70, 164)
    ax2.set_ylim(8.5, 35.5)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="#BBBBBB", fontsize=8.0, handlelength=1.6, borderpad=0.35, labelspacing=0.22)

    fig.tight_layout(pad=0.5, w_pad=1.0)
    _save(fig, "fig2_carson_conflict.pdf")


def plot_fig3_cont_frontier_feeders() -> None:
    """Fig. 3: 16-slab continuous vs discrete frontier + 28-feeder per-feeder dumbbell (0 bars, 1:1 7.16 in)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.50), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # --- Panel (a): Continuous 16-slab vs discrete 3-source frontiers ---
    df_c = pd.read_csv(ROOT / "outputs" / "continuous_source" / "continuous_frontier.csv")
    df_d = pd.read_csv(ROOT / "outputs" / "stage10" / "frontier.csv")

    for kind, col, lbl_c, lbl_d in [
        ("mixed", IEEE_PALETTE["navy"], "Mixed (16-slab cont.)", "Mixed (3-source disc.)"),
        ("drift", IEEE_PALETTE["teal"], "Drift (16-slab cont.)", "Drift (3-source disc.)"),
    ]:
        sc = df_c[df_c["kind"] == kind].sort_values("bits_per_request")
        sd = df_d[df_d["kind"] == kind].sort_values("bits_per_request")
        xc = np.r_[sc["bits_per_request"].to_numpy(), 1.15]
        yc = np.r_[sc["capacity_pct"].to_numpy(), sc["capacity_pct"].iloc[-1]]
        xd = np.r_[sd["bits_per_request"].to_numpy(), 1.15]
        yd = np.r_[sd["capacity"].to_numpy() * 100.0, sd["capacity"].iloc[-1] * 100.0]

        ax1.plot(xd, yd, "--", color=col, lw=1.15, alpha=0.65, label=lbl_d)
        ax1.plot(xc, yc, "-", color=col, lw=1.9, label=lbl_c)

    # Mark 0.5-bit continuous points
    ax1.scatter([0.5, 0.4943], [90.85, 92.65],
                color=[IEEE_PALETTE["navy"], IEEE_PALETTE["teal"]],
                s=34, zorder=6, edgecolors="black", linewidths=0.75)
    ax1.axvline(0.5, color="#888888", linestyle=":", lw=0.85, zorder=1)
    ax1.annotate("92.65%", xy=(0.4943, 92.65), xytext=(0.56, 91.55),
                 fontsize=8.0, fontweight="bold", color=IEEE_PALETTE["teal"],
                 arrowprops=dict(arrowstyle="->", color=IEEE_PALETTE["teal"], lw=0.8))
    ax1.annotate("90.85%", xy=(0.5, 90.85), xytext=(0.56, 89.75),
                 fontsize=8.0, fontweight="bold", color=IEEE_PALETTE["navy"],
                 arrowprops=dict(arrowstyle="->", color=IEEE_PALETTE["navy"], lw=0.8))
    ax1.text(0.03, 87.6, "0-bit: 87.2% / 90.0%", fontsize=8.0, color="#333333")

    ax1.set_title("(a) Exact DP frontiers across 28 feeders", fontsize=9.0, pad=5)
    ax1.set_xlabel("Added comparator bits / request", fontsize=8.5)
    ax1.set_ylabel("Certified requested power (%)", fontsize=8.5)
    ax1.set_xlim(-0.03, 1.12)
    ax1.set_ylim(86.5, 95.3)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="#BBBBBB", fontsize=8.0, handlelength=1.8, borderpad=0.32, labelspacing=0.20)

    # --- Panel (b): Per-feeder 0-bit -> 0.5-bit sorted dumbbell across all 28 feeders ---
    pf = pd.read_csv(ROOT / "outputs" / "continuous_source" / "per_feeder_16slab.csv")
    pf = pf.sort_values("cap_0p5b_pct").reset_index(drop=True)
    y_idx = np.arange(1, len(pf) + 1)

    ax2.axvline(90.0, color="#888888", linestyle=":", lw=0.85, zorder=1)
    ax2.axvline(82.5, color=IEEE_PALETTE["crimson"], linestyle="--", lw=0.95, zorder=1)

    for idx_i, row in pf.iterrows():
        yi = idx_i + 1
        col = IEEE_PALETTE["teal"] if row["kind"] == "drift" else IEEE_PALETTE["navy"]
        c0 = row["cap_0b_pct"]
        c5 = row["cap_0p5b_pct"]
        ax2.plot([c0, c5], [yi, yi], "-", color=col, lw=1.15, alpha=0.85, zorder=3)

    for kind, col, mk, lbl in [
        ("drift", IEEE_PALETTE["teal"], "o", "Drift (16 feeders)"),
        ("mixed", IEEE_PALETTE["navy"], "s", "Mixed (12 feeders)"),
    ]:
        sub = pf[pf["kind"] == kind]
        ys = sub.index.to_numpy() + 1
        ax2.scatter(sub["cap_0b_pct"], ys, facecolors="white", edgecolors=col,
                    marker=mk, s=22, linewidths=0.9, zorder=4)
        ax2.scatter(sub["cap_0p5b_pct"], ys, facecolors=col, edgecolors="black",
                    marker=mk, s=26, linewidths=0.5, zorder=5, label=lbl)

    # Dummy legend entry for hollow=0-bit
    ax2.scatter([], [], facecolors="white", edgecolors="#444444", marker="o", s=22,
                linewidths=0.9, label="Hollow: 0-bit floor")

    ax2.text(82.9, 25.2, "Worst:\n82.5%", fontsize=8.0, color=IEEE_PALETTE["crimson"],
             fontweight="bold", ha="left", va="top")
    ax2.text(72.0, 14.0, "21/28 gain\nMed: 91.5-92.5%", fontsize=8.0, color="#222222",
             ha="left", va="center")

    ax2.set_title("(b) Per-feeder 16-slab gain (0 to 0.5 bit)", fontsize=9.0, pad=5)
    ax2.set_xlabel("Slab-averaged certified capacity (%)", fontsize=8.5)
    ax2.set_ylabel("Feeder rank (sorted by 0.5-bit)", fontsize=8.5)
    ax2.set_xlim(69.5, 101.8)
    ax2.set_ylim(0.0, 29.2)
    ax2.set_yticks([1, 7, 14, 21, 28])
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="#BBBBBB", fontsize=8.0, handletextpad=0.35, borderpad=0.30, labelspacing=0.20)

    fig.tight_layout(pad=0.5, w_pad=1.0)
    _save(fig, "fig3_cont_frontier_feeders.pdf")


def plot_fig4_online_ood() -> None:
    """Fig. 4: Cross-window failure breakdown (1 bar axis) & repaired OOD guard frontier (1:1 7.16 in)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.42))

    # --- Panel (a): Stacked bar failure breakdown (clean academic labels, NO dr=0/update/both) ---
    labels = ["Frozen\n0-bit", "Frozen\n2-bit", "Hardened 2-bit\n(+4% R)"]
    rural_ac = np.array([25, 40, 33])
    urban_ac = np.array([8, 88, 85])
    margin_only = np.array([38 - 33, 142 - 128, 131 - 118])  # 5, 14, 13
    x = np.arange(len(labels))
    w = 0.50

    ax1.bar(x, rural_ac, w, color=IEEE_PALETTE["navy"], edgecolor="black", lw=0.75, label="Rural AC exc.")
    ax1.bar(x, urban_ac, w, bottom=rural_ac, color=IEEE_PALETTE["crimson"], edgecolor="black",
            lw=0.75, hatch="///", label="Urban AC exc.")
    ax1.bar(x, margin_only, w, bottom=rural_ac + urban_ac, color="#DCDFE3", edgecolor="black",
            lw=0.75, label="Margin only")

    totals = rural_ac + urban_ac + margin_only
    acs = rural_ac + urban_ac
    for xi, tot, ac in zip(x, totals, acs):
        ax1.text(xi, tot + 4.5, f"{tot} exp.\n({ac} AC)", ha="center", va="bottom", fontsize=8.0)

    ax1.set_title(r"(a) Cross-window failure breakdown ($n\!=\!6{,}336$)", fontsize=9.0, pad=5)
    ax1.set_ylabel("Expired late centers (of 6,336)", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(0, 210)
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="#BBBBBB", fontsize=8.0, handlelength=1.1, columnspacing=0.65,
               handletextpad=0.35, borderpad=0.28)

    # --- Panel (b): Online OOD guard frontier (REPAIRED Oracle label + >=8.0 pt fonts!) ---
    # Data verified directly from outputs/online/online_summary.csv
    # Uniform backoff path: hardened_dr04 (118, 94.65) -> uniform_backoff_1 (4, 84.65) -> uniform_backoff_2 (1, 74.65)
    ux = [1, 4, 118]
    uy = [74.65, 84.65, 94.65]
    # Blind OOD-triggered fallback Pareto frontier:
    # band_ood_vi_2 (1, 83.43) -> global_ood_vi_2 (2, 88.43) -> global_ood_vi_1 (5, 91.54) -> band_ood_i_1 (13, 92.75) -> hardened_dr04 (118, 94.65)
    ox = [1, 2, 5, 13, 118]
    oy = [83.43, 88.43, 91.54, 92.75, 94.65]

    # Reference horizontal line for in-window 2-bit oracle (94.51%)
    ax2.axhline(94.51, color="#777777", linestyle=":", lw=1.0, zorder=1)
    ax2.text(58.0, 95.3, "In-window 2-bit ref. (94.5%)", fontsize=8.0, color="#444444", ha="left")

    ax2.plot(ux, uy, "--s", color="#6C757D", lw=1.25, ms=4.8, zorder=3, label="Uniform backoff (0, -1, -2)")
    ax2.plot(ox, oy, "-", color=IEEE_PALETTE["navy"], lw=1.8, zorder=4, label="Blind OOD-triggered fallback")

    # Distinct markers for key points
    ax2.scatter([1], [83.43], color=IEEE_PALETTE["teal"], s=44, zorder=6, edgecolors="black", lw=0.75)
    ax2.scatter([2, 5], [88.43, 91.54], color=IEEE_PALETTE["navy"], s=38, zorder=6, edgecolors="black", lw=0.75)
    ax2.scatter([13], [92.75], color=IEEE_PALETTE["navy"], marker="D", s=38, zorder=6, edgecolors="black", lw=0.75)
    ax2.scatter([58], [89.51], color=IEEE_PALETTE["amber"], marker="^", s=44, zorder=6, edgecolors="black", lw=0.75)
    ax2.plot([1, 58, 118], [83.43, 89.51, 94.65], ":", color="#999999", lw=0.9, zorder=2)

    # Clean, non-overlapping annotations (>= 8.0 pt everywhere!)
    ax2.annotate("Hardened 2-bit\n(no guard, 118 AC)",
                 xy=(118, 94.65), xytext=(95, 88.2),
                 fontsize=8.0, color="#444444", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8))
    ax2.annotate("Root $I_0$ (-1): 92.8%",
                 xy=(13, 92.75), xytext=(11, 97.3),
                 fontsize=8.0, color=IEEE_PALETTE["navy"],
                 arrowprops=dict(arrowstyle="->", color=IEEE_PALETTE["navy"], lw=0.8))
    ax2.annotate("Global (-2): 88.4%",
                 xy=(2, 88.43), xytext=(14, 90.1),
                 fontsize=8.0, color=IEEE_PALETTE["navy"],
                 arrowprops=dict(arrowstyle="->", color=IEEE_PALETTE["navy"], lw=0.8))
    ax2.annotate("Site $V$ (-1): 58 AC",
                 xy=(58, 89.51), xytext=(56, 84.3),
                 fontsize=8.0, color=IEEE_PALETTE["amber"],
                 arrowprops=dict(arrowstyle="->", color=IEEE_PALETTE["amber"], lw=0.8))
    ax2.annotate("Uniform -1 (84.7%)",
                 xy=(4, 84.65), xytext=(15, 84.3),
                 fontsize=8.0, color="#555555",
                 arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8))
    ax2.annotate("Band (-2): 83.4%\n(0 valid-bg AC)",
                 xy=(1, 83.43), xytext=(17, 79.0),
                 fontsize=8.0, fontweight="bold", color=IEEE_PALETTE["teal"],
                 arrowprops=dict(arrowstyle="->", color=IEEE_PALETTE["teal"], lw=0.9))
    ax2.text(7.0, 74.2, "Uniform -2 (74.7%)", fontsize=8.0, color="#555555")

    ax2.set_title("(b) Online OOD guard vs. worst-case capacity", fontsize=9.0, pad=5)
    ax2.set_xlabel("Nominal AC exceedances (of 6,336)", fontsize=8.5)
    ax2.set_ylabel("Worst-case delivered capacity (%)", fontsize=8.5)
    ax2.set_xlim(-5, 128)
    ax2.set_ylim(72.5, 99.5)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="#BBBBBB", fontsize=8.0, handlelength=1.6, borderpad=0.30, labelspacing=0.20)

    fig.tight_layout(pad=0.5, w_pad=1.0)
    _save(fig, "fig4_online_ood.pdf")


def main() -> None:
    apply_ieee_style()
    plot_fig1_framework()
    plot_fig2_carson_conflict()
    plot_fig3_cont_frontier_feeders()
    plot_fig4_online_ood()


if __name__ == "__main__":
    main()
