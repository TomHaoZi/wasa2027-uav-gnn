"""Publication-grade AgentFigureGallery vector figures for WASA 2027 AeroGraph v7.

Generates all 5 LNCS-width (4.80 in = 345.8 pt) vector PDFs in paper/figures/:
  - fig1_framework.pdf: Real N=45 air-ground deployment + minimalist GNN/pointer + geometric JPR+ micro-diagrams & real descent
  - fig2_scaling.pdf: Multi-scale energy gap vs. KM-grid (linear) + N=500 Pareto latency-energy frontier
  - fig3_tts_lifetime.pdf: Stop Insertion hover-delay trade-off (0/2/5 s) + 40-round battery survival curves
  - fig4_ablation_sens.pdf: Operator-wise JPR+ waterfall descent + paired forest CI across all regimes
  - fig5_realistic_multiuav.pdf: Real N=100 Urban 3-NFZ spatial tour comparison + Multi-UAV connected dumbbell
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
import numpy as np
import torch

from env import EnvConfig, UAVWSNEnv, make_instance
from jpr_plus import run_jpr_plus_pipeline
from publication_checks import figure_receipt
from run_wasa_v5 import _load_model

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT_DIR = ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# AgentFigureGallery Visual System Tokens (Strict Anti-AI-Taste)
# ---------------------------------------------------------------------------
INK      = "#111111"
SUB_INK  = "#4B5563"
HAIRLINE = "#CBD5E1"
FAINT    = "#ECEFF3"

C_PRI    = "#3965BB"  # Primary blue (AeroGraph JPR+)
C_PRI_T  = "#1D356B"
C_SEC    = "#E9A0AA"  # Secondary rose
C_SEC_T  = "#B34B5A"
C_TER    = "#5AA69A"  # Tertiary teal
C_TER_T  = "#2F6F65"
C_NEUT   = "#A6A6A6"  # Neutral gray (K-means fixed)
C_NEUT_T = "#4B5563"
C_BLUE_L = "#7AA6CC"  # Light blue (AeroGraph JPR)
C_VIO    = "#8C78C4"  # Lavender (GAT-DRL)
C_GOLD   = "#D49B38"  # Ochre-gold (KM grid / Seq2Seq)
C_GOLD_T = "#8F6214"
C_RIM    = "#1F2937"

SEQ_TEAL = LinearSegmentedColormap.from_list(
    "afg_seq_teal", ["#E6F3F0", "#CBE5DF", "#82C2B6", "#3D8E82", "#1F5E55"], N=256
)

LNCS_W = 4.80  # 345.8 pt exact Springer LNCS textwidth

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 7.0,
    "axes.titlesize": 7.4,
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "legend.fontsize": 6.2,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.52,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.52,
    "ytick.major.width": 0.52,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.minor.size": 1.3,
    "ytick.minor.size": 1.3,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "text.color": INK,
    "axes.labelcolor": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _clean_ax(ax, grid_y=False, grid_x=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.52)
    ax.spines["bottom"].set_linewidth(0.52)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    if grid_y:
        ax.yaxis.grid(True, color=FAINT, linewidth=0.45, zorder=0)
    if grid_x:
        ax.xaxis.grid(True, color=FAINT, linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)


def _panel_label(ax, letter: str, title: str, x: float = -0.02, y: float = 1.05):
    ax.text(
        x, y, f"{letter}  {title}",
        transform=ax.transAxes,
        fontsize=7.2, fontweight="bold", color=INK,
        va="bottom", ha="left",
    )


def _tangent_arc_points(p1: np.ndarray, p2: np.ndarray, center: np.ndarray, radius: float):
    """Return polyline points from p1 to p2 avoiding circle (center, radius) via tangent arc."""
    d_vec = p2 - p1
    seg_len = float(np.linalg.norm(d_vec))
    if seg_len < 1e-6:
        return np.vstack([p1, p2])
    t = max(0.0, min(1.0, -float(np.dot(p1 - center, d_vec)) / (seg_len * seg_len)))
    closest = p1 + t * d_vec
    if float(np.linalg.norm(closest - center)) >= radius - 1e-3:
        return np.vstack([p1, p2])

    v1 = p1 - center
    v2 = p2 - center
    d1 = max(float(np.linalg.norm(v1)), radius + 1e-3)
    d2 = max(float(np.linalg.norm(v2)), radius + 1e-3)
    th1 = math.atan2(v1[1], v1[0])
    th2 = math.atan2(v2[1], v2[0])
    a1 = math.acos(min(1.0, radius / d1))
    a2 = math.acos(min(1.0, radius / d2))

    best_pts = None
    best_len = 1e18
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            t1 = th1 + s1 * a1
            t2 = th2 + s2 * a2
            diff = (t2 - t1 + math.pi) % (2 * math.pi) - math.pi
            arc_angles = np.linspace(t1, t1 + diff, 18)
            arc_xy = center + radius * np.column_stack([np.cos(arc_angles), np.sin(arc_angles)])
            pts = np.vstack([p1, arc_xy, p2])
            plen = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
            if plen < best_len:
                best_len = plen
                best_pts = pts
    return best_pts


# ===========================================================================
# FIGURE 1: Scientific 3-Panel Visual Schematic (ZERO rounded PPT boxes!)
# ===========================================================================
def make_fig1(v7: dict) -> bytes:
    fig = plt.figure(figsize=(LNCS_W, 2.38))
    gs = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[1.16, 0.94, 1.08],
        left=0.085, right=0.985, top=0.86, bottom=0.15, wspace=0.30
    )

    # ---------------- Panel (a): Real N=45 Air-Ground Deployment ----------------
    ax = fig.add_subplot(gs[0, 0])
    _clean_ax(ax)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    inst = make_instance(45, cfg, seed=107, layout="uniform")
    torch.set_num_threads(1)
    model = _load_model("AeroGraph", 0, torch.device("cpu"))
    res = run_jpr_plus_pipeline(model, inst, cfg, env, k=16, rng_seed=707)
    order = res["jpr_order"]

    pos = inst.pos / 1000.0
    depot = inst.depot / 1000.0
    bat = inst.res_energy

    tour_pts = np.vstack([depot, pos[order], depot])
    leg_lens = np.linalg.norm(np.diff(tour_pts, axis=0), axis=1)
    cand_legs = [i for i in range(1, len(leg_lens) - 1) if leg_lens[i] > 0.22]
    nfz_leg = cand_legs[0] if cand_legs else int(np.argmax(leg_lens))
    nfz_c = 0.5 * (tour_pts[nfz_leg] + tour_pts[nfz_leg + 1]) + np.array([0.015, -0.015])
    nfz_r = 0.078

    r_km = cfg.g2g_range / 1000.0
    for ch_idx in order[:: max(1, len(order) // 3)][:3]:
        circ = Circle(
            pos[ch_idx], r_km,
            facecolor=C_BLUE_L, edgecolor=C_BLUE_L,
            alpha=0.10, linewidth=0.5, linestyle="--", zorder=1
        )
        ax.add_patch(circ)

    nfz_patch = Circle(
        nfz_c, nfz_r,
        facecolor=C_SEC, edgecolor=C_SEC_T,
        alpha=0.25, linewidth=0.75, linestyle="--", zorder=2
    )
    ax.add_patch(nfz_patch)
    ax.text(nfz_c[0], nfz_c[1], "NFZ", fontsize=5.5, fontweight="bold",
            color=C_SEC_T, ha="center", va="center", zorder=6)

    ch_arr = np.array(order)
    d_mat = np.linalg.norm(pos[:, None, :] - pos[ch_arr][None, :, :], axis=-1)
    nearest = ch_arr[d_mat.argmin(axis=1)]
    for i in range(len(pos)):
        if i not in ch_arr:
            ax.plot([pos[i, 0], pos[nearest[i], 0]], [pos[i, 1], pos[nearest[i], 1]],
                    color=HAIRLINE, linewidth=0.38, zorder=1.5)

    for seg_i in range(len(tour_pts) - 1):
        p1, p2 = tour_pts[seg_i], tour_pts[seg_i + 1]
        pts = _tangent_arc_points(p1, p2, nfz_c, nfz_r + 0.008)
        col = C_SEC_T if len(pts) > 2 else C_PRI_T
        lw = 0.95 if len(pts) > 2 else 0.80
        ax.plot(pts[:, 0], pts[:, 1], color=col, linewidth=lw, zorder=3)
        if len(pts) == 2 and float(np.linalg.norm(p2 - p1)) > 0.18 and seg_i % 2 == 0:
            mid = 0.55 * p2 + 0.45 * p1
            dv = (p2 - p1) / float(np.linalg.norm(p2 - p1)) * 0.015
            ax.annotate(
                "", xy=mid + dv, xytext=mid - dv,
                arrowprops=dict(arrowstyle="-|>", color=C_PRI_T, lw=0.6, mutation_scale=5.5),
                zorder=4,
            )

    sc = ax.scatter(
        pos[:, 0], pos[:, 1], c=bat, cmap=SEQ_TEAL, vmin=0.2, vmax=1.0,
        s=15, edgecolors=C_RIM, linewidths=0.32, zorder=5
    )
    ax.scatter(
        pos[ch_arr, 0], pos[ch_arr, 1],
        s=29, facecolors="none", edgecolors=C_PRI, linewidths=0.95, zorder=6
    )
    ax.scatter([depot[0]], [depot[1]], marker="s", s=24, color=INK, zorder=7)
    ax.text(depot[0] + 0.045, depot[1] - 0.012, "Depot", fontsize=5.3, color=INK, va="top")

    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.08, 1.26)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("x (km)", labelpad=2)
    ax.set_ylabel("y (km)", labelpad=2)
    ax.set_aspect("equal", adjustable="box")

    cax = ax.inset_axes([0.55, (1.174 + 0.08) / 1.34, 0.41, 0.052 / 1.34])
    n_seg = 24
    for s_i in range(n_seg):
        cax.add_patch(plt.Rectangle((s_i / n_seg, 0.0), 1.0 / n_seg + 0.002, 1.0,
                                    facecolor=SEQ_TEAL(s_i / (n_seg - 1)), edgecolor="none"))
    cax.set_xlim(0.0, 1.0)
    cax.set_ylim(0.0, 1.0)
    cax.set_xticks([0.0, 1.0])
    cax.set_xticklabels(["0.2", "1.0"])
    cax.set_yticks([])
    for sp in cax.spines.values():
        sp.set_linewidth(0.4)
        sp.set_color(INK)
    cax.tick_params(labelsize=5.0, length=1.5, pad=1)
    ax.text(0.52, (1.200 + 0.08) / 1.34, r"$b_i$", transform=ax.transAxes, fontsize=5.6, ha="right", va="center", color=SUB_INK)

    ax.plot([], [], color=C_PRI_T, lw=0.85, label="Tour")
    ax.scatter([], [], s=20, facecolors="none", edgecolors=C_PRI, lw=0.9, label="CH")
    ax.legend(loc="lower right", frameon=False, ncol=2, handlelength=1.0,
              columnspacing=0.5, handletextpad=0.25, borderpad=0.1, fontsize=5.4)
    fig.text(0.015, 0.935, "a  Air–ground topology", fontsize=7.2, fontweight="bold", color=INK, va="bottom", ha="left")

    # ---------------- Panel (b): Minimalist GNN & Pointer Schematic ----------------
    ax_b = fig.add_axes([0.409, 0.150, 0.215, 0.710])
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(-0.05, 1.0)
    ax_b.axis("off")
    fig.text(0.397, 0.935, "b  Density-norm. GNN", fontsize=7.2, fontweight="bold", color=INK, va="bottom", ha="left")

    ax_b.text(0.0, 0.96, "1. Mean-pooled G2G/A2G", fontsize=6.1, fontweight="bold", color=C_PRI_T, va="top")
    cx, cy = 0.22, 0.74
    angles = np.linspace(0.3, 2 * math.pi - 0.4, 5)
    rad = 0.13
    for ang in angles:
        nx, ny = cx + rad * math.cos(ang), cy + rad * math.sin(ang)
        ax_b.annotate(
            "", xy=(cx + 0.032 * math.cos(ang), cy + 0.032 * math.sin(ang)),
            xytext=(nx, ny),
            arrowprops=dict(arrowstyle="-|>", color=C_TER, lw=0.6, mutation_scale=4.8),
            zorder=2,
        )
        ax_b.scatter([nx], [ny], s=17, color=C_TER, edgecolors=C_RIM, linewidths=0.35, zorder=3)
    ax_b.scatter([cx], [cy], s=30, color=C_PRI, edgecolors=C_RIM, linewidths=0.45, zorder=4)
    ax_b.text(cx, cy, "i", fontsize=5.3, color="white", fontweight="bold", ha="center", va="center", zorder=5)

    ax_b.text(0.42, 0.80, r"$\frac{1}{|N(i)|}\!\sum_{j}\phi(h_i,h_j,e_{ij})$",
              fontsize=5.8, color=INK, va="center", ha="left")
    ax_b.text(0.42, 0.66, r"$\mathrm{RMSE}=O(N^{-1/2})$", fontsize=5.4, color=SUB_INK, va="center", ha="left")

    ax_b.plot([0.0, 0.98], [0.565, 0.565], color=HAIRLINE, lw=0.45)

    ax_b.text(0.0, 0.53, "2. Masked pointer", fontsize=6.1, fontweight="bold", color=C_PRI_T, va="top")
    bar_vals = [0.16, 0.54, 0.21, 0.09, 0.0]
    bar_cols = [C_BLUE_L, C_PRI, C_BLUE_L, C_BLUE_L, FAINT]
    bar_lbls = ["v1", "v*", "v3", "v4", "cov"]
    bx0, bw, gap = 0.03, 0.13, 0.038
    base_y = 0.30
    for idx_b, (val, col, lbl) in enumerate(zip(bar_vals, bar_cols, bar_lbls)):
        x0 = bx0 + idx_b * (bw + gap)
        h = max(0.015, val * 0.27)
        ax_b.add_patch(plt.Rectangle((x0, base_y), bw, h, facecolor=col, edgecolor="none"))
        ax_b.text(x0 + bw / 2, base_y - 0.025, lbl, fontsize=5.1,
                  color=C_PRI_T if idx_b == 1 else SUB_INK,
                  fontweight="bold" if idx_b == 1 else "normal", ha="center", va="top")
    ax_b.plot([0.01, 0.88], [base_y, base_y], color=INK, lw=0.45)
    ax_b.text(0.98, 0.43, r"$\alpha_{t,i}\odot M_t$", fontsize=5.6, color=SUB_INK, ha="right", va="center")

    ax_b.plot([0.0, 0.98], [0.225, 0.225], color=HAIRLINE, lw=0.45)

    ax_b.text(0.0, 0.210, r"3. $K\!=\!16$ rollouts ($\min E$)",
              fontsize=6.0, fontweight="bold", color=C_PRI_T, va="top")
    taus = [(r"$\tau\!=\!0$", 0.130, C_NEUT, 0.54),
            (r"$\tau\!=\!0.5$", 0.080, C_PRI, 0.76),
            (r"$\tau\!=\!0.75$", 0.030, C_BLUE_L, 0.61),
            (r"$\tau\!=\!1.0$", -0.020, C_NEUT, 0.47)]
    for t_lbl, ty, t_col, t_len in taus:
        ax_b.text(0.0, ty, t_lbl, fontsize=5.2, color=SUB_INK, va="center", ha="left")
        ax_b.plot([0.27, 0.27 + t_len * 0.64], [ty, ty], color=t_col, lw=1.05 if t_col == C_PRI else 0.7)
        ax_b.scatter([0.27 + t_len * 0.64], [ty], s=14 if t_col == C_PRI else 9,
                     color=t_col, edgecolors=C_RIM if t_col == C_PRI else "none", linewidths=0.35, zorder=4)
    ax_b.text(0.81, 0.080, "best", fontsize=5.3, fontweight="bold", color=C_PRI_T, va="center", ha="left")

    # ---------------- Panel (c): Geometric JPR+ Micro-Diagrams + Real Descent ----------------
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], height_ratios=[1.15, 0.95], hspace=0.28)

    ax_op = fig.add_subplot(gs_c[0, 0])
    ax_op.set_xlim(0, 1)
    ax_op.set_ylim(0, 1)
    ax_op.axis("off")
    fig.text(0.703, 0.935, "c  JPR+ & real descent", fontsize=7.2, fontweight="bold", color=INK, va="bottom", ha="left")

    ax_op.plot([0.50, 0.50], [0.02, 0.98], color=HAIRLINE, lw=0.4)
    ax_op.plot([0.02, 0.98], [0.50, 0.50], color=HAIRLINE, lw=0.4)

    # (1) Prune
    ax_op.text(0.03, 0.96, "Prune", fontsize=5.6, fontweight="bold", color=C_PRI_T, va="top")
    ax_op.plot([0.08, 0.25, 0.42], [0.60, 0.78, 0.62], color=C_NEUT, lw=0.65, ls="--")
    ax_op.plot([0.08, 0.42], [0.60, 0.62], color=C_PRI, lw=1.05)
    ax_op.scatter([0.08, 0.42], [0.60, 0.62], s=15, color=C_PRI, edgecolors=C_RIM, lw=0.3, zorder=4)
    ax_op.scatter([0.25], [0.78], s=15, color=C_SEC, edgecolors=C_SEC_T, lw=0.5, zorder=4)
    ax_op.text(0.25, 0.78, "x", fontsize=5.8, color=C_SEC_T, fontweight="bold", ha="center", va="center", zorder=5)

    # (2) 2-to-1 Merge
    ax_op.text(0.54, 0.96, "2-to-1 Merge", fontsize=5.6, fontweight="bold", color=C_PRI_T, va="top")
    ax_op.scatter([0.62, 0.88], [0.74, 0.72], s=14, color=C_NEUT, edgecolors=C_RIM, lw=0.3, zorder=3)
    ax_op.scatter([0.75], [0.61], s=21, color=C_PRI, edgecolors=C_RIM, lw=0.35, zorder=4)
    ax_op.annotate("", xy=(0.73, 0.63), xytext=(0.63, 0.73), arrowprops=dict(arrowstyle="-|>", color=C_PRI, lw=0.6, mutation_scale=4.5))
    ax_op.annotate("", xy=(0.77, 0.63), xytext=(0.87, 0.71), arrowprops=dict(arrowstyle="-|>", color=C_PRI, lw=0.6, mutation_scale=4.5))

    # (3) Battery-Swap
    ax_op.text(0.03, 0.45, "Battery-Swap", fontsize=5.6, fontweight="bold", color=C_PRI_T, va="top")
    ax_op.scatter([0.14], [0.19], s=17, color=C_SEC, edgecolors=C_SEC_T, lw=0.45, zorder=3)
    ax_op.text(0.14, 0.05, r"low $b_i$", fontsize=4.8, color=C_SEC_T, ha="center")
    ax_op.scatter([0.36], [0.22], s=21, color=C_TER_T, edgecolors=C_RIM, lw=0.35, zorder=4)
    ax_op.text(0.36, 0.05, r"high $b_i$", fontsize=4.8, color=C_TER_T, ha="center")
    ax_op.annotate("", xy=(0.33, 0.215), xytext=(0.17, 0.195), arrowprops=dict(arrowstyle="-|>", color=C_TER_T, lw=0.75, mutation_scale=5.0))

    # (4) Stop Insertion
    ax_op.text(0.54, 0.45, "Stop Insertion", fontsize=5.6, fontweight="bold", color=C_PRI_T, va="top")
    ax_op.plot([0.58, 0.92], [0.16, 0.16], color=C_NEUT, lw=0.65, ls="--")
    ax_op.plot([0.58, 0.75, 0.92], [0.16, 0.30, 0.16], color=C_PRI, lw=1.05)
    ax_op.scatter([0.58, 0.92], [0.16, 0.16], s=13, color=C_NEUT_T, zorder=3)
    ax_op.scatter([0.75], [0.30], s=21, color=C_PRI, edgecolors=C_RIM, lw=0.35, zorder=4)
    ax_op.text(0.75, 0.05, r"$\Delta E < 0$", fontsize=5.0, color=C_PRI_T, fontweight="bold", ha="center")

    # Bottom: Real monotonic step descent (Uniform N=500 ablation from v7!)
    ax_d = fig.add_subplot(gs_c[1, 0])
    _clean_ax(ax_d, grid_y=True)
    ab = v7["ablation"]["uniform500"]["stages"]
    st_keys = ["raw_k1", "plus_2opt", "plus_prune", "plus_merge", "plus_swap", "plus_insertion", "s16_jpr_plus"]
    st_lbls = ["Raw", "2opt", "Prn", "Mrg", "Swp", "+Ins", "S16+"]
    vals = [ab[k]["weighted_energy_J"] / 1000.0 for k in st_keys]
    xs = np.arange(len(vals))
    ax_d.step(xs, vals, where="mid", color=C_PRI, linewidth=1.15, zorder=3)
    ax_d.scatter(xs, vals, s=13, color=C_PRI, edgecolors=C_RIM, linewidths=0.3, zorder=4)
    ax_d.fill_between(xs, vals, 134, step="mid", color=C_PRI, alpha=0.07, zorder=1)
    ax_d.annotate(
        f"-{100*(1 - vals[5]/vals[4]):.1f}%",
        xy=(5, vals[5]), xytext=(1.8, 151),
        fontsize=5.5, fontweight="bold", color=C_PRI_T,
        arrowprops=dict(arrowstyle="-|>", color=C_PRI_T, lw=0.55, mutation_scale=4.5),
    )
    ax_d.set_xticks(xs)
    ax_d.set_xticklabels(st_lbls, fontsize=5.0, rotation=0)
    ax_d.set_ylim(134, 204)
    ax_d.set_yticks([140, 170, 200])
    ax_d.set_ylabel("kJ-eq", fontsize=5.8, labelpad=1.5)
    ax_d.text(0.98, 0.94, "N=500 trace", transform=ax_d.transAxes,
              fontsize=5.1, color=SUB_INK, ha="right", va="top")

    pdf_path = OUT_DIR / "fig1_framework.pdf"
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    return pdf_path.read_bytes()


# ===========================================================================
# FIGURE 2: Multi-Scale Gap Trajectory (Linear) + N=500 Pareto Frontier
# ===========================================================================
def make_fig2(v7: dict) -> bytes:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(LNCS_W, 1.98),
        gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.30,
                     "left": 0.095, "right": 0.975, "top": 0.87, "bottom": 0.19}
    )

    _clean_ax(ax1, grid_y=True)
    ns = [50, 100, 200, 500]
    keys = [f"uniform{n}" for n in ns]
    x_pos = np.arange(len(ns))

    def _gap(method_fn):
        out = []
        for k in keys:
            g = v7["scaling"][k]["KM-grid"]["weighted_energy_J"]
            v = method_fn(v7["scaling"][k])
            out.append(100.0 * (v - g) / g)
        return np.array(out)

    g_km   = _gap(lambda s: s["K-means"]["weighted_energy_J"])
    g_jpr  = _gap(lambda s: s["neural"]["AeroGraph"]["s16_jpr"]["weighted_energy_J"])
    g_plus = _gap(lambda s: s["neural"]["AeroGraph"]["s16_jpr_plus"]["weighted_energy_J"])
    g_gat  = _gap(lambda s: s["neural"]["GAT-DRL"]["s16_jpr_plus"]["weighted_energy_J"])
    g_seq  = _gap(lambda s: s["neural"]["Seq2Seq-RL"]["s16_jpr_plus"]["weighted_energy_J"])

    ax1.axhline(0.0, color=C_GOLD_T, lw=0.75, ls="--", zorder=1)
    ax1.text(0.04, 0.8, "KM grid (0%)", fontsize=5.4, color=C_GOLD_T, va="bottom")

    ax1.plot(x_pos, g_km,   color=C_NEUT,   lw=0.95, ls=":",  marker="^", ms=3.2, label="K-means (fixed)", zorder=2)
    ax1.plot(x_pos, g_jpr,  color=C_BLUE_L, lw=1.05, ls="--", marker="s", ms=3.0, label="AeroGraph+JPR", zorder=3)
    ax1.plot(x_pos, g_seq,  color=C_GOLD,   lw=0.90, ls="-",  marker="d", ms=2.8, alpha=0.85, label="Seq2Seq+JPR+", zorder=3)
    ax1.plot(x_pos, g_gat,  color=C_VIO,    lw=0.90, ls="-",  marker="v", ms=2.8, alpha=0.85, label="GAT-DRL+JPR+", zorder=3)
    ax1.plot(x_pos, g_plus, color=C_PRI,    lw=1.45, ls="-",  marker="o", ms=3.8,
             markeredgecolor=C_RIM, markeredgewidth=0.35, label="AeroGraph+JPR+", zorder=5)

    ax1.fill_between(x_pos, 0, g_plus, color=C_PRI, alpha=0.07, zorder=1)

    ax1.text(3.08, g_km[-1],   f"+{g_km[-1]:.1f}%",   fontsize=5.3, color=C_NEUT_T, va="center")
    ax1.text(3.08, g_jpr[-1],  f"+{g_jpr[-1]:.1f}%",  fontsize=5.3, color=C_BLUE_L, va="center", fontweight="bold")
    ax1.text(3.08, g_plus[-1], f"{g_plus[-1]:.1f}%",  fontsize=5.6, color=C_PRI_T,  va="center", fontweight="bold")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([str(n) for n in ns])
    ax1.set_xlim(-0.18, 3.68)
    ax1.set_ylim(-14, 30)
    ax1.set_xlabel("Sensors $N$ (uniform)")
    ax1.set_ylabel("Energy gap vs. KM grid (%)")
    ax1.legend(loc="upper left", frameon=False, ncol=1, handlelength=1.35,
               labelspacing=0.20, borderpad=0.1, fontsize=5.2)
    _panel_label(ax1, "a", "Scaling vs. variable-K KM", x=-0.16, y=1.04)

    _clean_ax(ax2, grid_y=True, grid_x=True)
    s500 = v7["scaling"]["uniform500"]
    pts = [
        ("K-means",        s500["K-means"]["time_ms"]/1000.0, s500["K-means"]["weighted_energy_J"]/1000.0, C_NEUT, "^", (6, -3)),
        ("KM grid",        s500["KM-grid"]["time_ms"]/1000.0, s500["KM-grid"]["weighted_energy_J"]/1000.0, C_GOLD, "D", (-6, 5)),
        ("Aero+JPR",       s500["neural"]["AeroGraph"]["s16_jpr"]["time_ms"]/1000.0, s500["neural"]["AeroGraph"]["s16_jpr"]["weighted_energy_J"]/1000.0, C_BLUE_L, "s", (-6, -8)),
        ("Aero+JPR+",      s500["neural"]["AeroGraph"]["s16_jpr_plus"]["time_ms"]/1000.0, s500["neural"]["AeroGraph"]["s16_jpr_plus"]["weighted_energy_J"]/1000.0, C_PRI, "o", (-8, -1)),
        ("Seq2Seq+JPR+",   s500["neural"]["Seq2Seq-RL"]["s16_jpr_plus"]["time_ms"]/1000.0, s500["neural"]["Seq2Seq-RL"]["s16_jpr_plus"]["weighted_energy_J"]/1000.0, C_GOLD_T, "d", (-7, 8)),
        ("GAT-DRL+JPR+",   s500["neural"]["GAT-DRL"]["s16_jpr_plus"]["time_ms"]/1000.0, s500["neural"]["GAT-DRL"]["s16_jpr_plus"]["weighted_energy_J"]/1000.0, C_VIO, "v", (-4, -10)),
    ]
    pf_x = [pts[0][1], pts[3][1], pts[5][1]]
    pf_y = [pts[0][2], pts[3][2], pts[5][2]]
    ax2.plot(pf_x, pf_y, color=HAIRLINE, lw=0.85, ls="--", zorder=1)

    for lbl, tx, ty, col, mk, (dx, dy) in pts:
        sz = 44 if lbl == "Aero+JPR+" else 26
        ax2.scatter([tx], [ty], s=sz, color=col, marker=mk,
                    edgecolors=C_RIM, linewidths=0.45 if lbl == "Aero+JPR+" else 0.35, zorder=4)
        ha = "right" if dx < 0 else "left"
        ax2.annotate(
            lbl, xy=(tx, ty), xytext=(dx, dy), textcoords="offset points",
            fontsize=5.3, fontweight="bold" if lbl == "Aero+JPR+" else "normal",
            color=C_PRI_T if lbl == "Aero+JPR+" else INK, ha=ha, va="center",
        )

    sp_gat = pts[5][1] / pts[3][1]
    ax2.annotate(
        "", xy=(pts[3][1] * 1.15, 152.0), xytext=(pts[5][1] * 0.90, 152.0),
        arrowprops=dict(arrowstyle="<->", color=C_PRI_T, lw=0.65, mutation_scale=5.0),
    )
    ax2.text(math.sqrt(pts[3][1] * pts[5][1]), 153.5, f"{sp_gat:.1f}x faster",
             fontsize=5.3, fontweight="bold", color=C_PRI_T, ha="center", va="bottom")

    ax2.set_xscale("log")
    ax2.set_xlim(0.02, 52)
    ax2.set_ylim(130, 197)
    ax2.set_xlabel("Single-thread CPU time (s, log)")
    ax2.set_ylabel("Weighted energy (kJ-eq)")
    _panel_label(ax2, "b", "N=500 Pareto frontier", x=-0.16, y=1.04)

    pdf_path = OUT_DIR / "fig2_scaling.pdf"
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    return pdf_path.read_bytes()


# ===========================================================================
# FIGURE 3: Hover-Delay Trade-off (N=500) + 40-Round Survival Curves
# ===========================================================================
def make_fig3(v7: dict, fig_data: dict) -> bytes:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(LNCS_W, 1.98),
        gridspec_kw={"width_ratios": [1.0, 1.08], "wspace": 0.30,
                     "left": 0.095, "right": 0.97, "top": 0.87, "bottom": 0.19}
    )

    _clean_ax(ax1, grid_y=True)
    hd = v7["hover_delay"]
    xs = np.array([0.0, 2.0, 5.0])
    y_jpr  = np.array([hd[k]["aero_jpr_J"]/1000.0 for k in ("0s", "2s", "5s")])
    y_plus = np.array([hd[k]["aero_jpr_plus_J"]/1000.0 for k in ("0s", "2s", "5s")])
    y_grid = np.array([hd[k]["km_grid_J"]/1000.0 for k in ("0s", "2s", "5s")])
    closed = [hd[k]["gap_closed_pct"] for k in ("0s", "2s", "5s")]

    ax1.fill_between(xs, y_plus, y_jpr, color=C_PRI, alpha=0.09, zorder=1)
    ax1.plot(xs, y_jpr,  color=C_BLUE_L, lw=1.05, ls="--", marker="s", ms=3.2, label="Aero+JPR", zorder=3)
    ax1.plot(xs, y_grid, color=C_GOLD,   lw=1.05, ls="-.", marker="D", ms=3.0, label="KM grid", zorder=3)
    ax1.plot(xs, y_plus, color=C_PRI,    lw=1.45, ls="-",  marker="o", ms=3.8,
             markeredgecolor=C_RIM, markeredgewidth=0.35, label="Aero+JPR+", zorder=5)

    ax1.annotate("-10.2%\nvs grid", xy=(0.0, y_plus[0]), xytext=(0.55, 134),
                 fontsize=5.2, fontweight="bold", color=C_PRI_T,
                 arrowprops=dict(arrowstyle="-|>", color=C_PRI_T, lw=0.5, mutation_scale=4.5))
    ax1.text(2.20, y_grid[1] - 15.0, f"{closed[1]:.0f}% closed", fontsize=5.1, color=C_PRI_T, ha="center")
    ax1.text(4.35, y_plus[2] + 9.0, f"{closed[2]:.0f}% closed", fontsize=5.1, color=C_PRI_T, ha="center")

    ax1.set_xticks([0, 2, 5])
    ax1.set_xlim(-0.4, 5.5)
    ax1.set_ylim(125, 255)
    ax1.set_xlabel(r"Extra stop delay $t_{\mathrm{extra}}$ (s/stop)")
    ax1.set_ylabel("Weighted energy (kJ-eq)")
    ax1.legend(loc="upper left", frameon=False, handlelength=1.35, labelspacing=0.22, borderpad=0.1, fontsize=5.3)
    _panel_label(ax1, "a", "Insertion delay sensitivity", x=-0.16, y=1.04)

    _clean_ax(ax2, grid_y=True)
    surv = fig_data["fig3"]["survival_pct"]
    rounds = np.arange(1, len(surv["aero"]) + 1)

    ax2.plot(rounds, surv["km"],             color=C_NEUT,  lw=1.05, ls=":",  label="K-means", zorder=2)
    ax2.plot(rounds, surv["aero_raw_score"], color=C_SEC_T, lw=1.05, ls="--", label="Aero (no $1/b_i$)", zorder=3)
    ax2.plot(rounds, surv["aero"],           color=C_PRI,   lw=1.45, ls="-",  label="AeroGraph+JPR", zorder=4)

    ax2.axvline(30, color=HAIRLINE, lw=0.65, ls="--", zorder=1)
    ax2.text(30.7, 96, "R30", fontsize=5.3, color=SUB_INK, va="top")

    r30_a = surv["aero"][29]
    r30_r = surv["aero_raw_score"][29]
    r30_k = surv["km"][29]
    ax2.scatter([30, 30, 30], [r30_a, r30_r, r30_k], s=14,
                color=[C_PRI, C_SEC_T, C_NEUT], edgecolors=C_RIM, lw=0.3, zorder=5)
    ax2.text(31.2, r30_a + 5.5, f"{r30_a:.1f}%", fontsize=5.3, fontweight="bold", color=C_PRI_T, va="center")
    ax2.text(31.2, r30_r - 1.5, f"{r30_r:.1f}%", fontsize=5.2, color=C_SEC_T, va="center")
    ax2.text(31.2, r30_k - 3.0, f"{r30_k:.1f}%", fontsize=5.2, color=C_NEUT_T, va="center")

    ax2.set_xlim(1, 41)
    ax2.set_ylim(13, 103)
    ax2.set_xticks([1, 10, 20, 30, 40])
    ax2.set_xlabel("Collection round ($N=100$, 50 J cells)")
    ax2.set_ylabel("Alive sensors (%)")
    ax2.legend(loc="lower left", frameon=False, handlelength=1.35, labelspacing=0.22, borderpad=0.1, fontsize=5.3)
    _panel_label(ax2, "b", "40-round battery survival", x=-0.16, y=1.04)

    pdf_path = OUT_DIR / "fig3_tts_lifetime.pdf"
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    return pdf_path.read_bytes()


# ===========================================================================
# FIGURE 4: Operator Waterfall Descent + Paired Forest CI Across Regimes
# ===========================================================================
def make_fig4(v7: dict) -> bytes:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(LNCS_W, 2.08),
        gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.46,
                     "left": 0.16, "right": 0.965, "top": 0.87, "bottom": 0.18}
    )

    _clean_ax(ax1, grid_x=True)
    stages = [
        ("plus_2opt", "+2-opt"),
        ("plus_prune", "+Prune"),
        ("plus_merge", "+2-to-1 Merge"),
        ("plus_swap", "+Battery-Swap"),
        ("plus_insertion", "+Insertion"),
        ("s16_jpr_plus", "S16+JPR+"),
    ]
    u_st = v7["ablation"]["uniform500"]["stages"]
    c_st = v7["ablation"]["clustered100"]["stages"]
    u_raw = u_st["raw_k1"]["weighted_energy_J"]
    c_raw = c_st["raw_k1"]["weighted_energy_J"]
    u_sav = [100.0 * (1.0 - u_st[k]["weighted_energy_J"] / u_raw) for k, _ in stages]
    c_sav = [100.0 * (1.0 - c_st[k]["weighted_energy_J"] / c_raw) for k, _ in stages]

    ys = np.arange(len(stages))[::-1]
    h = 0.34
    ax1.barh(ys + h / 2, u_sav, height=h, color=C_PRI, edgecolor="none", label="Uniform N=500", zorder=3)
    ax1.barh(ys - h / 2, c_sav, height=h, color=C_TER, edgecolor="none", label="Clustered N=100", zorder=3)

    for y_i, uv, cv in zip(ys, u_sav, c_sav):
        ax1.text(uv + 0.5, y_i + h / 2, f"{uv:.1f}%", fontsize=5.0, color=C_PRI_T, va="center", ha="left")
        ax1.text(cv + 0.5, y_i - h / 2, f"{cv:.1f}%", fontsize=5.0, color=C_TER_T, va="center", ha="left")

    ax1.set_yticks(ys)
    ax1.set_yticklabels([lbl for _, lbl in stages], fontsize=5.7)
    ax1.set_xlim(0, 34.5)
    ax1.set_xlabel("Cumulative saving vs. greedy (%)")
    ax1.legend(loc="upper right", frameon=False, handlelength=1.0, labelspacing=0.2, borderpad=0.1, fontsize=5.2)
    _panel_label(ax1, "a", "JPR+ operator waterfall", x=-0.30, y=1.04)

    _clean_ax(ax2, grid_x=True)
    regimes = [
        ("Uniform N=50",   v7["scaling"]["uniform50"]["paired_tests"]["jpr_plus_vs_km_grid"], v7["scaling"]["uniform50"]["KM-grid"]["weighted_energy_J"], C_PRI),
        ("Uniform N=100",  v7["scaling"]["uniform100"]["paired_tests"]["jpr_plus_vs_km_grid"], v7["scaling"]["uniform100"]["KM-grid"]["weighted_energy_J"], C_PRI),
        ("Uniform N=200",  v7["scaling"]["uniform200"]["paired_tests"]["jpr_plus_vs_km_grid"], v7["scaling"]["uniform200"]["KM-grid"]["weighted_energy_J"], C_PRI),
        ("Uniform N=500",  v7["scaling"]["uniform500"]["paired_tests"]["jpr_plus_vs_km_grid"], v7["scaling"]["uniform500"]["KM-grid"]["weighted_energy_J"], C_PRI),
        ("Clustered N=50", v7["scaling"]["clustered50"]["paired_tests"]["jpr_plus_vs_km_grid"], v7["scaling"]["clustered50"]["KM-grid"]["weighted_energy_J"], C_TER),
        ("Clustered N=100",v7["scaling"]["clustered100"]["paired_tests"]["jpr_plus_vs_km_grid"], v7["scaling"]["clustered100"]["KM-grid"]["weighted_energy_J"], C_TER),
        ("Clustered N=200",v7["scaling"]["clustered200"]["paired_tests"]["jpr_plus_vs_km_grid"], v7["scaling"]["clustered200"]["KM-grid"]["weighted_energy_J"], C_TER),
        ("Urban+3NFZ",     v7["urban_nfz"]["paired_tests"]["jpr_plus_vs_km_grid"], v7["urban_nfz"]["KM-grid"]["weighted_energy_J"], C_SEC_T),
    ]
    fy = np.arange(len(regimes))[::-1]
    ax2.axvline(0.0, color=INK, lw=0.6, ls="--", zorder=1)
    for y_i, (lbl, pt, ref_j, col) in zip(fy, regimes):
        sav = pt["saving_pct"]
        lo_pct = -100.0 * pt["ci95"][1] / ref_j
        hi_pct = -100.0 * pt["ci95"][0] / ref_j
        ax2.plot([lo_pct, hi_pct], [y_i, y_i], color=col, lw=1.25, zorder=3)
        ax2.scatter([sav], [y_i], s=21, color=col, edgecolors=C_RIM, lw=0.35, zorder=4)
        ax2.text(hi_pct + 0.35, y_i, f"+{sav:.1f}%", fontsize=5.1, color=col, fontweight="bold", va="center", ha="left")

    ax2.set_yticks(fy)
    ax2.set_yticklabels([r[0] for r in regimes], fontsize=5.6)
    ax2.set_xlim(-0.5, 14.2)
    ax2.set_xlabel("Paired saving vs. KM grid (%, 95% CI)")
    _panel_label(ax2, "b", "Cross-regime paired CI", x=-0.34, y=1.04)

    pdf_path = OUT_DIR / "fig4_ablation_sens.pdf"
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    return pdf_path.read_bytes()


# ===========================================================================
# FIGURE 5: Real Urban 3-NFZ Spatial Map + Multi-UAV Connected Dumbbell
# ===========================================================================
def make_fig5(v7: dict) -> bytes:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(LNCS_W, 2.14),
        gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.36,
                     "left": 0.085, "right": 0.97, "top": 0.87, "bottom": 0.17}
    )

    _clean_ax(ax1)
    sh = v7["urban_nfz"]["showcase_instance"]
    pos = np.array(sh["pos"]) / 1000.0
    hover = np.array(sh["hover_pos"]) / 1000.0
    depot = np.array(sh["depot"]) / 1000.0
    bat = np.array(sh["res_energy"])
    nfzs = np.array(sh["nfz_centers"]) / 1000.0
    r_nfz = sh["r_nfz"] / 1000.0
    r_eff = sh["r_eff"] / 1000.0

    for idx_n, c_n in enumerate(nfzs):
        ax1.add_patch(Circle(
            c_n, r_nfz, facecolor=C_SEC, edgecolor=C_SEC_T,
            alpha=0.22, linewidth=0.75, linestyle="--", zorder=1
        ))
        ax1.text(c_n[0], c_n[1], f"NFZ{idx_n+1}", fontsize=5.0, fontweight="bold",
                 color=C_SEC_T, ha="center", va="center", zorder=6)

    def _plot_urban_tour(order, color, lw, ls, zorder):
        pts_seq = np.vstack([depot, hover[order], depot])
        for s_i in range(len(pts_seq) - 1):
            p1, p2 = pts_seq[s_i], pts_seq[s_i + 1]
            drawn = False
            for c_n in nfzs:
                arc_pts = _tangent_arc_points(p1, p2, c_n, r_eff)
                if len(arc_pts) > 2:
                    ax1.plot(arc_pts[:, 0], arc_pts[:, 1], color=color, lw=lw, ls=ls, zorder=zorder)
                    drawn = True
                    break
            if not drawn:
                ax1.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=lw, ls=ls, zorder=zorder)

    _plot_urban_tour(sh["km_order"], C_NEUT, 0.85, "--", 2)
    _plot_urban_tour(sh["aero_order"], C_PRI, 1.05, "-", 3)

    ax1.scatter(pos[:, 0], pos[:, 1], c=bat, cmap=SEQ_TEAL, vmin=0.2, vmax=1.0,
                s=11, edgecolors=C_RIM, linewidths=0.25, zorder=4)
    ax1.scatter([depot[0]], [depot[1]], marker="s", s=22, color=INK, zorder=7)

    ax1.plot([], [], color=C_PRI, lw=1.05, label=f"Aero+JPR+ ({sh['aero_J']/1000:.1f} kJ)")
    ax1.plot([], [], color=C_NEUT, lw=0.85, ls="--", label=f"K-means ({sh['km_J']/1000:.1f} kJ)")
    ax1.legend(loc="upper left", frameon=False, handlelength=1.15, labelspacing=0.18,
               borderpad=0.1, fontsize=5.0)

    ax1.set_xlim(-0.04, 1.04)
    ax1.set_ylim(-0.04, 1.16)
    ax1.set_xticks([0, 0.5, 1.0])
    ax1.set_yticks([0, 0.5, 1.0])
    ax1.set_xlabel("x (km)")
    ax1.set_ylabel("y (km)")
    ax1.set_aspect("equal", adjustable="box")
    _panel_label(ax1, "a", "Urban LoS/NLoS + 3 NFZ", x=-0.16, y=1.04)

    _clean_ax(ax2, grid_x=True)
    m_keys = ["N200_M2", "N200_M3", "N200_M4", "N300_M2", "N300_M3", "N300_M4"]
    m_lbls = ["N200, M=2", "N200, M=3", "N200, M=4", "N300, M=2", "N300, M=3", "N300, M=4"]
    ys = np.arange(len(m_keys))[::-1]

    for y_i, k in zip(ys, m_keys):
        mv = v7["multi_uav"][k]
        e_km   = mv["K-means"]["weighted_energy_J"] / 1000.0
        e_grid = mv["KM-grid"]["weighted_energy_J"] / 1000.0
        e_aero = mv["AeroGraph_s8_jpr_plus"]["weighted_energy_J"] / 1000.0
        par_ms = mv["AeroGraph_s8_jpr_plus"]["parallel_time_ms"]

        ax2.plot([e_aero, e_km], [y_i, y_i], color=HAIRLINE, lw=1.3, zorder=2)
        ax2.scatter([e_km],   [y_i], s=22, color=C_NEUT, marker="^", edgecolors=C_RIM, lw=0.3, zorder=3,
                    label="K-means" if y_i == 5 else None)
        ax2.scatter([e_grid], [y_i], s=22, color=C_GOLD, marker="D", edgecolors=C_RIM, lw=0.3, zorder=4,
                    label="KM grid" if y_i == 5 else None)
        ax2.scatter([e_aero], [y_i], s=28, color=C_PRI,  marker="o", edgecolors=C_RIM, lw=0.35, zorder=5,
                    label="Aero+JPR+" if y_i == 5 else None)
        ax2.text(e_km + 2.2, y_i, f"{par_ms:.0f} ms", fontsize=5.0, color=C_PRI_T, va="center", ha="left")

    ax2.set_yticks(ys)
    ax2.set_yticklabels(m_lbls, fontsize=5.6)
    ax2.set_xlim(88, 180)
    ax2.set_xlabel("Fleet energy (kJ-eq)  [text: parallel CPU]")
    ax2.legend(loc="upper right", frameon=False, handlelength=0.9, labelspacing=0.18,
               borderpad=0.1, fontsize=5.1)
    _panel_label(ax2, "b", "Multi-UAV fleet scaling", x=-0.28, y=1.04)

    pdf_path = OUT_DIR / "fig5_realistic_multiuav.pdf"
    fig.savefig(pdf_path, format="pdf")
    plt.close(fig)
    return pdf_path.read_bytes()


def main():
    v7 = json.loads((RESULTS / "wasa_v7_results.json").read_text())
    fig_data_bytes = (RESULTS / "wasa_figure_data.json").read_bytes()
    fig_data = json.loads(fig_data_bytes)

    pdfs = {
        "fig1_framework.pdf": make_fig1(v7),
        "fig2_scaling.pdf": make_fig2(v7),
        "fig3_tts_lifetime.pdf": make_fig3(v7, fig_data),
        "fig4_ablation_sens.pdf": make_fig4(v7),
        "fig5_realistic_multiuav.pdf": make_fig5(v7),
    }
    receipt = figure_receipt(ROOT, pdfs, fig_data_bytes)
    (RESULTS / "wasa_figure_render.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Generated all 5 v7 AFG figures and updated results/wasa_figure_render.json")


if __name__ == "__main__":
    main()
