"""Generate AgentFigureGallery-compliant Figure 6 (Test-Time Scaling & Multi-Round Lifetime) for WASA 2027."""
from __future__ import annotations

from pathlib import Path
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WASA_JSON = str(Path(__file__).resolve().parent / "results/wasa_extra.json")
SUM_JSON = str(Path(__file__).resolve().parent / "results/summary.json")
PAPER_FIG_DIR = str(Path(__file__).resolve().parent / "archive/figures")
CHECK_DIR = str(Path(__file__).resolve().parent / "check_wasa")
os.makedirs(PAPER_FIG_DIR, exist_ok=True)
os.makedirs(CHECK_DIR, exist_ok=True)

# AgentFigureGallery Visual System Tokens
INK = "#111111"
SUB_INK = "#4B5563"
HAIRLINE = "#CBD5E1"
C_AERO   = "#3965BB"
C_AERO_T = "#1D356B"
C_AERO2  = "#1F5E55"
C_SEQ    = "#D9A74A"
C_SEQ_T  = "#9A6B16"
C_ACO    = "#8C78C4"
C_KM     = "#63A996"
C_GREEDY = "#B34B5A"
C_NEUT   = "#A6A6A6"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "font.size": 7.6,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.52,
    "xtick.major.width": 0.52,
    "ytick.major.width": 0.52,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "xtick.major.pad": 1.8,
    "ytick.major.pad": 1.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.52)
        ax.spines[sp].set_color(INK)
    ax.tick_params(direction="out", length=2.0, width=0.52, pad=1.8, colors=INK)


def main():
    w = json.loads(open(WASA_JSON).read())
    s = json.loads(open(SUM_JSON).read())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.45), gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.30})

    # =========================================================================
    # Panel a: Test-Time Scaling Pareto (N=30 Optimality Gap vs CPU Latency)
    # =========================================================================
    style_axes(ax1)
    n30_tts = w["exp_a_tts"]["uniform"]["30"]
    ks = [1, 4, 8, 16]
    xs_tts = [n30_tts[f"K{k}"]["opt2_ms"] for k in ks]
    ys_tts = [n30_tts[f"K{k}"]["gap_vs_ils_2opt_pct"] for k in ks]

    # Plot Pareto trajectory for AeroGraph-S_K+2opt
    ax1.plot(xs_tts, ys_tts, color=C_AERO, lw=1.6, zorder=4)
    ax1.scatter(xs_tts, ys_tts, s=34, color=C_AERO, edgecolor="#1F2937", linewidth=0.35, zorder=5)

    # Direct labels for K=1, 4, 8, 16
    offsets = {
        1:  (-6, -12),
        4:  (4,  5),
        8:  (6,  4),
        16: (6, -10),
    }
    for k, x, y in zip(ks, xs_tts, ys_tts):
        dx, dy = offsets[k]
        lbl = f"S{k}+2opt ({y:.1f}%)" if k in (1, 16) else f"S{k}"
        ax1.annotate(
            lbl, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.5, fontweight="bold" if k == 16 else "normal",
            color=C_AERO_T, ha="center" if dx == 0 else ("left" if dx > 0 else "right"), va="center",
        )

    # Baselines at N=30 from summary.json
    u30 = s["uniform_scaling"]["30"]
    gap30 = s["optimality_gap_N30"]
    baselines = [
        ("Greedy+2opt", u30["Greedy+2opt"]["time_ms"], gap30["Greedy+2opt"], C_GREEDY, "s", (6, -1)),
        ("K-means-Rep", u30["K-means-Repair+2opt"]["time_ms"], gap30["K-means-Repair+2opt"], C_KM, "^", (6, 2)),
        ("Seq2Seq-RL", u30["Seq2Seq-RL"]["time_ms"], gap30["Seq2Seq-RL"], C_SEQ, "D", (0, -14)),
        ("ACO-Joint", u30["ACO-Joint"]["time_ms"], gap30["ACO-Joint"], C_ACO, "v", (-2, 13)),
    ]
    for name, tx, gy, col, mk, (dx, dy) in baselines:
        ax1.scatter([tx], [gy], s=30, color=col, marker=mk, edgecolor="#1F2937", linewidth=0.35, zorder=4)
        ax1.annotate(
            f"{name}\n(+{gy:.1f}%)", xy=(tx, gy), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.1, color=SUB_INK,
            ha="center" if dx == 0 else ("left" if dx > 0 else "right"), va="center", linespacing=1.05,
        )

    # Offline-ILS reference band
    ax1.axhline(0.0, color=HAIRLINE, ls="--", lw=0.75, zorder=1)
    ax1.text(0.55, 0.7, "Offline-ILS ref. (0%, 1804 ms)", fontsize=6.0, color=SUB_INK, ha="left", va="bottom")

    ax1.set_xscale("log")
    ax1.set_xlim(0.45, 320.0)
    ax1.set_ylim(-1.2, 26.5)
    ax1.set_xlabel("CPU Planning Latency (ms, log scale)")
    ax1.set_ylabel("Optimality Gap vs. Offline-ILS (%)")
    ax1.text(-0.14, 1.05, "a", transform=ax1.transAxes, fontsize=9.2, fontweight="bold", color=INK)
    ax1.text(-0.02, 1.05, "Test-Time Scaling Pareto (N=30)", transform=ax1.transAxes, fontsize=7.8, color=INK)

    # =========================================================================
    # Panel b: Multi-Round Network Lifetime Survival Curves (N=100, E_0=50 J)
    # =========================================================================
    style_axes(ax2)
    rounds = np.arange(0, w["exp_b_lifetime"]["max_rounds"] + 1)
    methods_plot = [
        ("AeroGraph",           C_AERO,   1.8, "-",  "AeroGraph"),
        ("Seq2Seq-RL",          C_SEQ,    1.2, "--", "Seq2Seq-RL"),
        ("K-means-Repair+2opt", C_KM,     1.2, "-.", "K-means-Rep"),
        ("ACO-Joint",           C_ACO,    1.1, ":",  "ACO-Joint"),
        ("Greedy+2opt",         C_GREEDY, 1.1, "-",  "Greedy+2opt"),
    ]
    for mkey, col, lw, ls, label in methods_plot:
        md = w["exp_b_lifetime"]["methods"][mkey]
        curve = np.array(md["alive_curve_mean"])
        std = np.array(md["alive_curve_seed_std"])
        ax2.plot(rounds, curve, color=col, lw=lw, ls=ls, label=label, zorder=4 if mkey == "AeroGraph" else 3)
        if mkey == "AeroGraph" and np.any(std > 0):
            ax2.fill_between(rounds, curve - std, curve + std, color=col, alpha=0.14, lw=0, zorder=2)

    # 75% survival (TND-25%) reference line & direct callout
    ax2.axhline(75.0, color=HAIRLINE, ls="--", lw=0.7, zorder=1)
    tnd_aero = w["exp_b_lifetime"]["methods"]["AeroGraph"]["tnd25_mean"]
    tnd_km = w["exp_b_lifetime"]["methods"]["K-means-Repair+2opt"]["tnd25_mean"]
    ax2.scatter([tnd_aero, tnd_km], [75.0, 75.0], s=22, color=[C_AERO, C_KM], edgecolor="#1F2937", lw=0.35, zorder=5)
    ax2.annotate(
        f"TND-25%: {tnd_aero:.1f} rds\n(+25.8% vs. K-means)",
        xy=(tnd_aero, 75.0), xytext=(22.5, 83.5),
        fontsize=6.2, fontweight="bold", color=C_AERO_T,
        arrowprops=dict(arrowstyle="-", color=C_AERO_T, lw=0.6),
        ha="left", va="center", linespacing=1.1,
    )

    ax2.set_xlim(0, 40)
    ax2.set_ylim(0, 104)
    ax2.set_xlabel("Mission Round (N=100, E₀ = 50 J)")
    ax2.set_ylabel("Surviving Sensors (%)")
    ax2.legend(loc="lower left", frameon=False, fontsize=6.4, handlelength=1.8, labelspacing=0.3)
    ax2.text(-0.13, 1.05, "b", transform=ax2.transAxes, fontsize=9.2, fontweight="bold", color=INK)
    ax2.text(-0.01, 1.05, "Multi-Round Network Survival", transform=ax2.transAxes, fontsize=7.8, color=INK)

    pdf_path = os.path.join(PAPER_FIG_DIR, "fig6_tts_lifetime.pdf")
    png_path = os.path.join(CHECK_DIR, "fig6_tts_lifetime.png")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
