"""Generate all 6 AgentFigureGallery-compliant IEEEtran vector figures for ICCCN 2027 (AeroGraph)."""
from __future__ import annotations

from pathlib import Path
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D

RESULTS_JSON = str(Path(__file__).resolve().parent / "results/summary.json")
FIG_DIR = str(Path(__file__).resolve().parent / "figures")
PAPER_FIG_DIR = str(Path(__file__).resolve().parent / "archive/figures")
CHECK_DIR = str(Path(__file__).resolve().parent / "check_afg")
for _d in (FIG_DIR, PAPER_FIG_DIR, CHECK_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# AgentFigureGallery Visual System Tokens
# ---------------------------------------------------------------------------
INK = "#111111"
SUB_INK = "#4B5563"
HAIRLINE = "#CBD5E1"
FAINT_GRID = "#ECEFF3"

# Harmonious muted Nature / AFG method palette (consistent across all figures)
C_AERO   = "#3965BB"   # Primary blue (text: #1D356B)
C_AERO_T = "#1D356B"
C_AERO2  = "#1F5E55"   # Deep sequential teal (tertiary)
C_TEAL   = "#5AA69A"
C_TEAL_T = "#2F6F65"
C_SEQ    = "#D9A74A"   # Muted ochre-gold (categorical #E8B968 darkened slightly for line legibility)
C_SEQ_T  = "#9A6B16"
C_ACO    = "#8C78C4"   # Muted lavender-violet
C_KM     = "#63A996"   # Muted sage-teal
C_GREEDY = "#B34B5A"   # Muted rose-crimson (secondary highlight text token)
C_ROSE_L = "#E9A0AA"   # Secondary light rose
C_BLUE_L = "#7AA6CC"   # Light sequential blue
C_NEUT   = "#A6A6A6"   # Neutral gray

# AFG Sequential Teal colormap (light mint-green -> deep forest-teal-green)
AFG_SEQ_TEAL = LinearSegmentedColormap.from_list(
    "afg_seq_teal",
    ["#F6FAF9", "#CBE5DF", "#82C2B6", "#3D8E82", "#1F5E55"],
    N=256,
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "font.size": 7.6,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.52,
    "xtick.major.width": 0.52,
    "ytick.major.width": 0.52,
    "xtick.minor.width": 0.42,
    "ytick.minor.width": 0.42,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "xtick.minor.size": 1.2,
    "ytick.minor.size": 1.2,
    "xtick.major.pad": 1.8,
    "ytick.major.pad": 1.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def style_axes(ax):
    """Apply AFG hairline chrome: no top/right spines, 0.52 pt ink spines, short ticks."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.52)
        ax.spines[sp].set_color(INK)
    ax.tick_params(direction="out", length=2.0, width=0.52, pad=1.8, colors=INK)


def add_panel_label(ax, letter: str, title: str, x: float = -0.11, y: float = 1.07):
    """Place bold lowercase panel letter aligned cleanly with subtle left-aligned title."""
    ax.text(
        x, y, letter,
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=9.2, fontweight="bold", color=INK,
    )
    ax.text(
        0.0, y, title,
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=8.0, fontweight="normal", color=INK,
    )


def save_fig(fig, name: str):
    for d in (FIG_DIR, PAPER_FIG_DIR):
        fig.savefig(os.path.join(d, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.06)
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), dpi=200, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: Framework Schematic (AFG flat hairline cards, narrow accent strips)
# ---------------------------------------------------------------------------
def plot_fig1_framework():
    fig, ax = plt.subplots(figsize=(7.16, 2.95))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 47.5)
    ax.axis("off")

    def card(x, y, w, h, step_num, title, lines, accent, tint):
        # Main flat hairline card
        rect = Rectangle((x, y), w, h, facecolor=tint, edgecolor="#D0D7E2", linewidth=0.55, zorder=2)
        ax.add_patch(rect)
        # Narrow top accent strip (2.0 pt visual weight)
        strip = Rectangle((x, y + h - 1.05), w, 1.05, facecolor=accent, edgecolor="none", zorder=3)
        ax.add_patch(strip)
        # Header divider hairline
        ax.plot([x + 1.0, x + w - 1.0], [y + h - 5.1, y + h - 5.1],
                color="#DCE3EC", lw=0.45, zorder=3)
        # Step badge + title
        ax.text(x + 1.2, y + h - 3.15, step_num, ha="left", va="center",
                fontsize=6.8, fontweight="bold", color=accent, zorder=4)
        ax.text(x + 4.3, y + h - 3.15, title, ha="left", va="center",
                fontsize=7.2, fontweight="bold", color=INK, zorder=4)
        # Body lines cleanly left-aligned with generous leading
        y_top = y + h - 7.1
        dy = (h - 8.4) / max(len(lines) - 1, 1)
        for i, (txt, is_sub) in enumerate(lines):
            ax.text(
                x + (1.3 if not is_sub else 2.4),
                y_top - i * dy,
                txt,
                ha="left", va="center",
                fontsize=5.80 if not is_sub else 5.65,
                color=INK if not is_sub else SUB_INK,
                zorder=4,
            )

    def ortho_arrow(x1, y1, x2, y2, color="#4B5563", lw=0.75):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=3.4,head_width=1.9",
            color=color, linewidth=lw, zorder=5,
        )
        ax.add_patch(arr)

    # Top closed-loop orthogonal feedback path (hairline dashed, unboxed label)
    fb_y = 41.2
    ax.plot([88.5, 88.5, 11.8], [36.8, fb_y, fb_y], color=C_AERO, lw=0.85, ls=(0, (3.5, 2.2)), zorder=3)
    ax.add_patch(FancyArrowPatch(
        (11.8, fb_y), (11.8, 36.7),
        arrowstyle="-|>,head_length=3.5,head_width=2.0",
        color=C_AERO, lw=0.85, zorder=5,
    ))
    ax.text(
        50.0, 44.6,
        r"Autoregressive closed-loop state update & mid-mission online replanning  "
        r"($\mathbf{u}_t$, uncovered mask, failed nodes)",
        ha="center", va="center", fontsize=6.6, color=C_AERO_T, fontweight="bold",
    )

    # Four flat hairline architectural cards
    card(
        0.8, 10.6, 22.4, 26.0, "01", "Air-Ground Graph",
        [
            (r"Ground sensors $v_i$ (16-D):", False),
            (r"pos, rel. UAV, dist. depot", True),
            (r"alive, uncov., selected", True),
            (r"cov. gain, G2G deg., density", True),
            (r"$\log N$, data $B_i$, battery $E_i^{\mathrm{res}}$", True),
            (r"UAV $\mathbf{u}_t$ (6-D), A2G (3-D)", False),
            (r"G2G edges: $d_{ij} \leq R_{\mathrm{g2g}}$", False),
        ],
        accent=C_AERO, tint="#F7FAFD",
    )

    card(
        26.0, 10.6, 23.2, 26.0, "02", "Heterogeneous GNN",
        [
            (r"$L=2$ layers ($D=64$, $56.6\mathrm{K}$)", False),
            (r"G2G mean-agg (scale-invariant):", False),
            (r"$w_{ij} = \exp(-d_{ij} / R_{\mathrm{g2g}})$", True),
            (r"$\mathbf{m}_i = \sum w_{ij}\mathbf{h}_j / \sum w_{ij}$", True),
            (r"A2G message: $\mathbf{u}_t + \mathbf{e}_i^{\mathrm{a2g}}$", False),
            (r"G2A mean-pool (uncovered)", False),
            (r"LayerNorm + GELU residual", False),
        ],
        accent=C_ACO, tint="#F9F8FC",
    )

    card(
        52.0, 10.6, 22.0, 26.0, "03", "Pointer Attention",
        [
            (r"Query: $\mathbf{q}_t = W_q [\mathbf{u}_t \,\|\, \mathbf{c}_t]$", False),
            (r"Keys: $\mathbf{k}_i = W_k \mathbf{h}_i$", False),
            (r"Logits: $C\tanh(\mathbf{k}_i^\top \mathbf{q}_t / \sqrt{D})$", False),
            (r"Feasibility mask:", False),
            (r"alive $\wedge$ $\neg$selected $\wedge$ gain$(i)>0$", True),
            (r"Output: next CH $a_t$", False),
            (r"Zero-shot transfer to any $N$", False),
        ],
        accent=C_GREEDY, tint="#FCF8F9",
    )

    card(
        76.8, 10.6, 22.4, 26.0, "04", "Joint Plan & Physics",
        [
            (r"CH tour + 100% coverage", False),
            (r"(optional 2-opt tour polish)", True),
            (r"Zeng et al. (2019) propulsion:", False),
            (r"$P_{\mathrm{hov}}=168.5\,$W, $P_{\mathrm{fly}}=138.5\,$W", True),
            (r"Lifetime-aware WSN energy:", False),
            (r"$E_{\mathrm{wsn}}^{\mathrm{bal}} = \sum e_i / E_i^{\mathrm{res}}$", True),
            (r"$E_{\mathrm{tot}} = E_{\mathrm{uav}} + w\,E_{\mathrm{wsn}}^{\mathrm{bal}}$", False),
        ],
        accent=C_TEAL_T, tint="#F6FAF9",
    )

    # Orthogonal forward connectors
    ortho_arrow(23.3, 23.6, 25.9, 23.6)
    ortho_arrow(49.3, 23.6, 51.9, 23.6)
    ortho_arrow(74.1, 23.6, 76.7, 23.6)

    # Bottom flat training summary strip (hairline + narrow left accent bar)
    ax.add_patch(Rectangle((0.8, 1.0), 98.4, 6.8, facecolor="#F4F7FB", edgecolor="#D0D7E2", linewidth=0.52, zorder=2))
    ax.add_patch(Rectangle((0.8, 1.0), 0.9, 6.8, facecolor=C_AERO, edgecolor="none", zorder=3))
    ax.text(
        50.4, 5.75,
        r"Trained only on small graphs $N \in \{30, 40, 50\}$: REINFORCE with greedy rollout baseline (Kool et al., 2019)",
        ha="center", va="center", fontsize=6.4, color=INK, fontweight="bold", zorder=4,
    )
    ax.text(
        50.4, 2.85,
        r"Domain randomization: 35% clustered hotspots + 50% pre-mission failures (0–15%)   |   Zero-shot deployment up to $N = 500$ ($10\times$)",
        ha="center", va="center", fontsize=6.2, color=SUB_INK, zorder=4,
    )

    save_fig(fig, "fig1_framework")


# ---------------------------------------------------------------------------
# Figure 2: Qualitative Trajectories on Canonical N=100 Instance 0
# ---------------------------------------------------------------------------
def plot_fig2_trajectories(S: dict):
    ts = S["traj_sample_N100"]
    pos = np.array(ts["pos"])
    res_e = np.array(ts["res_energy"])
    depot = np.array(ts["depot"])
    g2g_r = 220.0

    panels = [
        ("a", "Greedy+2opt",      ts["Greedy+2opt"], C_GREEDY),
        ("b", "ACO-Joint",        ts["ACO-Joint"],   C_ACO),
        ("c", "AeroGraph (Ours)", ts["AeroGraph"],   C_AERO),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.74), sharey=True)
    plt.subplots_adjust(wspace=0.10, top=0.77, bottom=0.15, left=0.075, right=0.895)

    sc_last = None
    for idx, (letter, title, info, col) in enumerate(panels):
        ax = axes[idx]
        style_axes(ax)
        order = info["order"]
        ch_arr = np.array(order, dtype=int)
        d = np.linalg.norm(pos[:, None, :] - pos[ch_arr][None, :, :], axis=-1)
        nearest = d.argmin(axis=1)

        # G2G member-to-CH links
        for i in range(len(pos)):
            c_id = ch_arr[nearest[i]]
            if i != c_id and d[i, nearest[i]] <= g2g_r + 1e-6:
                ax.plot([pos[i, 0], pos[c_id, 0]], [pos[i, 1], pos[c_id, 1]],
                        color="#CBD5E1", lw=0.45, alpha=0.85, zorder=1)

        # UAV tour
        pts = np.vstack([depot[None, :], pos[ch_arr], depot[None, :]])
        ax.plot(pts[:, 0], pts[:, 1], color=col, lw=1.30, alpha=0.92, zorder=3)

        # Ground sensors shaded by AFG sequential teal
        sc_last = ax.scatter(
            pos[:, 0], pos[:, 1], c=res_e, cmap=AFG_SEQ_TEAL, vmin=0.4, vmax=1.0,
            s=15, edgecolors="#1F2937", linewidths=0.30, zorder=4,
        )
        # Elected CH halo rings
        ax.scatter(
            pos[ch_arr, 0], pos[ch_arr, 1],
            s=44, facecolors="none", edgecolors=col, linewidths=1.15, zorder=5,
        )
        # Depot
        ax.scatter([depot[0]], [depot[1]], marker="s", s=38, color=INK, edgecolors="white", linewidths=0.35, zorder=6)

        ax.set_xlim(-40, 1040)
        ax.set_ylim(-40, 1040)
        ax.set_xticks([0, 500, 1000])
        ax.set_yticks([0, 500, 1000])
        ax.set_xlabel("x (m)")
        ax.set_aspect("equal", adjustable="box")

        # Bold lowercase panel letter + clean two-line header
        ax.text(0.0, 1.13, letter, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=9.2, fontweight="bold", color=INK)
        ax.text(0.11, 1.13, title, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=7.9, fontweight="bold" if idx == 2 else "normal",
                color=C_AERO_T if idx == 2 else INK)
        ax.text(0.11, 1.03,
                rf"$E = {info['E']/1000:.2f}\,$kJ-eq,  $K = {info['n_ch']}$",
                transform=ax.transAxes, ha="left", va="bottom",
                fontsize=6.9, color=SUB_INK)

    axes[0].set_ylabel("y (m)")

    # Frameless top legend
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#3D8E82", markeredgecolor="#1F2937",
               markeredgewidth=0.35, markersize=5.0, label=r"Sensor (color = $E_i^{\mathrm{res}}$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor=C_AERO,
               markeredgewidth=1.15, markersize=6.2, label="Selected CH"),
        Line2D([0], [0], color=C_AERO, lw=1.35, label="UAV trajectory"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=INK, markersize=5.0, label="Depot (0, 0)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.485, 0.995),
               ncol=4, frameon=False, columnspacing=1.25, handletextpad=0.40)

    # Sleek colorbar
    cbar_ax = fig.add_axes([0.912, 0.155, 0.013, 0.61])
    cb = fig.colorbar(sc_last, cax=cbar_ax)
    cb.outline.set_linewidth(0.52)
    cb.outline.set_edgecolor(INK)
    cb.ax.tick_params(labelsize=6.8, length=2.0, width=0.52, pad=1.8, colors=INK)
    cb.set_label(r"Residual battery $E_i^{\mathrm{res}}$", fontsize=7.2, labelpad=4)

    save_fig(fig, "fig2_trajectories")


# ---------------------------------------------------------------------------
# Figure 3: Zero-Shot Energy Scaling & Onboard Planning Latency
# ---------------------------------------------------------------------------
def plot_fig3_scaling(S: dict):
    Ns = [30, 50, 80, 100, 150, 200, 300, 500]
    us = S["uniform_scaling"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.86))
    plt.subplots_adjust(wspace=0.28, top=0.77, bottom=0.17, left=0.085, right=0.985)

    series = [
        ("Greedy+2opt",         C_GREEDY, "s", "--", 1.15, 3.8),
        ("ACO-Joint",           C_ACO,    "^", "-.", 1.20, 4.0),
        ("K-means-Repair+2opt", C_KM,     "D", ":",  1.25, 3.6),
        ("Seq2Seq-RL",          C_SEQ,    "v", "--", 1.30, 4.0),
        ("AeroGraph",           C_AERO,   "o", "-",  1.75, 4.3),
        ("AeroGraph+2opt",      C_AERO2,  "P", "-",  1.35, 4.3),
    ]

    for ax in (ax1, ax2):
        style_axes(ax)
        ax.axvspan(30, 50, color="#EEF4FA", alpha=0.85, zorder=0)
        ax.axvline(50, color=C_BLUE_L, lw=0.65, ls="--", zorder=1)

    for name, col, mk, ls, lw, ms in series:
        e_vals = [us[str(n)][name]["weighted_energy_J"] / 1000.0 for n in Ns]
        t_vals = [us[str(n)][name]["time_ms"] for n in Ns]
        z = 5 if "AeroGraph" in name else 3
        ax1.plot(Ns, e_vals, color=col, marker=mk, ls=ls, lw=lw, markersize=ms,
                 markeredgecolor="#1F2937", markeredgewidth=0.30, label=name, zorder=z)
        ax2.plot(Ns, t_vals, color=col, marker=mk, ls=ls, lw=lw, markersize=ms,
                 markeredgecolor="#1F2937", markeredgewidth=0.30, label=name, zorder=z)

    # Panel a: Energy scaling
    ax1.text(58, 330, "Train\n[30, 50]", ha="left", va="top",
             fontsize=6.3, color=C_AERO_T, fontweight="bold")
    ax1.set_xlabel(r"Number of ground sensors $N$")
    ax1.set_ylabel(r"Total energy cost $E_{\mathrm{tot}}$ (kJ-eq)")
    add_panel_label(ax1, "a", r"Zero-shot energy scaling (up to $10\times$)", x=-0.16, y=1.05)
    ax1.set_xlim(18, 522)
    ax1.set_ylim(25, 345)

    e_ag500 = us["500"]["AeroGraph"]["weighted_energy_J"] / 1000.0
    ax1.annotate(
        "−5.8% vs. Seq2Seq-RL\n−24.6% vs. ACO-Joint",
        xy=(497, e_ag500 - 3), xytext=(285, 58),
        fontsize=6.6, color=C_AERO_T, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", mutation_scale=7.5,
                        color=C_AERO, lw=0.75, shrinkA=2, shrinkB=4),
    )

    # Panel b: Latency (log scale)
    ax2.set_yscale("log")
    ax2.yaxis.grid(True, which="major", color=FAINT_GRID, linewidth=0.45, zorder=0)
    ax2.set_xlabel(r"Number of ground sensors $N$")
    ax2.set_ylabel("Single-instance CPU time (ms)")
    add_panel_label(ax2, "b", r"Onboard planning latency ($O(N\bar{d})$ vs. $O(N^2)$)", x=-0.16, y=1.05)
    ax2.set_xlim(18, 522)
    ax2.set_ylim(0.55, 2400)

    t_ag300 = us["300"]["AeroGraph"]["time_ms"]
    t_sq300 = us["300"]["Seq2Seq-RL"]["time_ms"]
    ax2.annotate(
        f"3.5× faster than Seq2Seq-RL\n(N = 300: {t_ag300:.0f} vs. {t_sq300:.0f} ms)",
        xy=(300, t_ag300 * 0.88), xytext=(178, 0.88),
        fontsize=6.5, color=C_AERO_T, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", mutation_scale=7.5,
                        color=C_AERO, lw=0.75, shrinkA=2, shrinkB=4),
    )

    # Frameless shared top legend
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.995),
               ncol=3, frameon=False, columnspacing=1.35, handletextpad=0.45, handlelength=2.0)
    save_fig(fig, "fig3_scaling")


# ---------------------------------------------------------------------------
# Figure 4: Robustness (Distinct Grammars: a = Grouped Bars, b = Connected Slopes)
# ---------------------------------------------------------------------------
def plot_fig4_robustness(S: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.86), gridspec_kw={"width_ratios": [1.32, 1.0]})
    plt.subplots_adjust(wspace=0.26, top=0.77, bottom=0.18, left=0.085, right=0.985)

    conds = ["Pre 0%", "Pre 10%", "Pre 20%", "Mid 10%", "Mid 20%"]
    methods = [
        ("Greedy+2opt",         C_GREEDY, "s", "--"),
        ("ACO-Joint",           C_ACO,    "^", "-."),
        ("K-means-Repair+2opt", C_KM,     "D", ":"),
        ("Seq2Seq-RL",          C_SEQ,    "v", "--"),
        ("AeroGraph",           C_AERO,   "o", "-"),
        ("AeroGraph+2opt",      C_AERO2,  "P", "-"),
    ]

    # Panel a: Grouped bar chart (no dark outlines, subtle tint on Mid-Mission half)
    style_axes(ax1)
    ax1.axvspan(2.5, 4.6, color="#F4F7FB", zorder=0)
    ax1.axvline(2.5, color=C_BLUE_L, ls="--", lw=0.70, zorder=1)

    x = np.arange(len(conds))
    w = 0.132
    for idx, (m, col, _, _) in enumerate(methods):
        vals = [
            S["pre_mission_failure_N100"]["0%"][m]["weighted_energy_J"] / 1000.0,
            S["pre_mission_failure_N100"]["10%"][m]["weighted_energy_J"] / 1000.0,
            S["pre_mission_failure_N100"]["20%"][m]["weighted_energy_J"] / 1000.0,
            S["mid_mission_replan_N100"]["10%"][m]["weighted_energy_J"] / 1000.0,
            S["mid_mission_replan_N100"]["20%"][m]["weighted_energy_J"] / 1000.0,
        ]
        ax1.bar(
            x + (idx - 2.5) * w, vals, width=w * 0.90,
            color=col, edgecolor="none", label=m, zorder=3,
        )

    ax1.text(1.0, 108.5, "Pre-mission attrition", ha="center", va="top",
             fontsize=6.8, fontweight="bold", color=SUB_INK)
    ax1.text(3.5, 108.5, "Mid-mission\nonline replan", ha="center", va="top",
             fontsize=6.8, fontweight="bold", color=C_AERO_T)
    ax1.set_xticks(x)
    ax1.set_xticklabels(conds, fontsize=7.0)
    ax1.set_xlim(-0.55, 4.55)
    ax1.set_ylim(50, 112)
    ax1.set_ylabel(r"Total energy cost $E_{\mathrm{tot}}$ (kJ-eq)")
    add_panel_label(ax1, "a", r"Node failure & online replanning ($N = 100$)", x=-0.14, y=1.05)

    # Panel b: Connected dot-slope chart across N = 50, 100, 200 (distinct chart grammar!)
    style_axes(ax2)
    c_ns = ["50", "100", "200"]
    xc = np.array([0, 1, 2], dtype=float)
    for m, col, mk, ls in methods:
        vals = [S["clustered_scaling"][n][m]["weighted_energy_J"] / 1000.0 for n in c_ns]
        lw = 1.65 if m == "AeroGraph" else (1.35 if m == "AeroGraph+2opt" else 1.15)
        ms = 4.6 if "AeroGraph" in m else 4.0
        z = 5 if "AeroGraph" in m else 3
        ax2.plot(
            xc, vals, color=col, marker=mk, ls=ls, lw=lw, markersize=ms,
            markeredgecolor="#1F2937", markeredgewidth=0.30, zorder=z,
        )

    # Direct clean right-edge value callouts at N=200 for key methods (staggered to avoid any collision)
    e200_gr = S["clustered_scaling"]["200"]["Greedy+2opt"]["weighted_energy_J"] / 1000.0
    e200_ac = S["clustered_scaling"]["200"]["ACO-Joint"]["weighted_energy_J"] / 1000.0
    e200_ag = S["clustered_scaling"]["200"]["AeroGraph+2opt"]["weighted_energy_J"] / 1000.0
    e200_km = S["clustered_scaling"]["200"]["K-means-Repair+2opt"]["weighted_energy_J"] / 1000.0
    ax2.text(2.07, e200_gr, f"{e200_gr:.1f}", va="center", ha="left", fontsize=6.4, color=C_GREEDY, fontweight="bold")
    ax2.text(2.07, e200_ac + 1.0, f"{e200_ac:.1f}", va="center", ha="left", fontsize=6.4, color=C_ACO)
    ax2.text(2.07, e200_ag - 0.8, f"{e200_ag:.1f}", va="center", ha="left", fontsize=6.4, color=C_AERO2, fontweight="bold")
    ax2.text(2.07, e200_km, f"{e200_km:.1f}", va="center", ha="left", fontsize=6.4, color=C_KM, fontweight="bold")

    ax2.set_xticks(xc)
    ax2.set_xticklabels([r"$N=50$", r"$N=100$", r"$N=200$"], fontsize=7.2)
    ax2.set_xlim(-0.22, 2.42)
    ax2.set_ylim(25, 122)
    ax2.set_ylabel(r"Total energy cost $E_{\mathrm{tot}}$ (kJ-eq)")
    add_panel_label(ax2, "b", "Non-uniform clustered hotspots", x=-0.18, y=1.05)

    # Frameless shared top legend (showing swatch + marker cues cleanly)
    leg_handles = [
        Line2D([0], [0], color=col, marker=mk, ls=ls, lw=1.4, markersize=4.2,
               markeredgecolor="#1F2937", markeredgewidth=0.30, label=m)
        for m, col, mk, ls in methods
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.51, 0.995),
               ncol=3, frameon=False, columnspacing=1.35, handletextpad=0.45, handlelength=2.0)
    save_fig(fig, "fig4_robustness")


# ---------------------------------------------------------------------------
# Figure 5: Four-Factor Ablation Study
# ---------------------------------------------------------------------------
def plot_fig5_ablation(S: dict):
    abl = S["ablation"]
    scenarios = [
        ("Uniform_N50",    "Uniform\nN = 50"),
        ("Uniform_N100",   "Uniform\nN = 100"),
        ("Uniform_N200",   "Uniform\nN = 200"),
        ("Uniform_N300",   "Uniform\nN = 300"),
        ("Clustered_N200", "Clustered\nN = 200"),
    ]
    variants = [
        ("AeroGraph",    "AeroGraph (Full)",  C_AERO),
        ("Abl_wo_Scale", "w/o Scale feats",   C_BLUE_L),
        ("Abl_wo_Aug",   "w/o Augmentation",  C_KM),
        ("Abl_wo_G2G",   "w/o G2G edges",     C_SEQ),
        ("Abl_SumAgg",   "Sum-Agg (no mean)", C_GREEDY),
    ]

    fig, ax = plt.subplots(figsize=(7.16, 2.75))
    plt.subplots_adjust(top=0.82, bottom=0.18, left=0.085, right=0.985)
    style_axes(ax)

    x = np.arange(len(scenarios))
    w = 0.155
    for idx, (vk, vlabel, col) in enumerate(variants):
        vals = [abl[sk][vk]["weighted_energy_J"] / 1000.0 for sk, _ in scenarios]
        bars = ax.bar(
            x + (idx - 2.0) * w, vals, width=w * 0.88,
            color=col, edgecolor="none", label=vlabel, zorder=3,
        )
        if vk in ("Abl_wo_G2G", "Abl_SumAgg"):
            tcol = C_SEQ_T if vk == "Abl_wo_G2G" else C_GREEDY
            for bi, (bar, (sk, _)) in enumerate(zip(bars, scenarios)):
                base = abl[sk]["AeroGraph"]["weighted_energy_J"] / 1000.0
                pct = 100.0 * (vals[bi] - base) / base
                cx = bar.get_x() + bar.get_width() / 2.0
                # Horizontal direct labels: shift w/o G2G slightly left to avoid touching Sum-Agg bar
                if vk == "Abl_wo_G2G":
                    ax.text(
                        cx - 0.03, bar.get_height() + 4.5,
                        f"+{pct:.1f}%",
                        ha="center", va="bottom", fontsize=6.5, fontweight="bold",
                        color=tcol,
                    )
                else:
                    ax.text(
                        cx, bar.get_height() + 4.5,
                        f"+{pct:.1f}%",
                        ha="center", va="bottom", fontsize=6.7, fontweight="bold",
                        color=tcol,
                    )

    ax.set_xticks(x)
    ax.set_xticklabels([sl for _, sl in scenarios], fontsize=7.3)
    ax.set_ylabel(r"Total energy cost $E_{\mathrm{tot}}$ (kJ-eq)")
    ax.set_ylim(0, 285)
    ax.set_xlim(-0.55, 4.55)

    # Frameless 5-column top legend
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.18), ncol=5,
              frameon=False, fontsize=7.0, columnspacing=1.0, handletextpad=0.35, handlelength=1.2)
    save_fig(fig, "fig5_ablation")


# ---------------------------------------------------------------------------
# Figure 6: Efficiency & Optimality Gap (a = Scatter, b = Horizontal Bars)
# ---------------------------------------------------------------------------
def plot_fig6_efficiency(S: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.74), gridspec_kw={"width_ratios": [1.05, 1.0]})
    plt.subplots_adjust(wspace=0.34, top=0.84, bottom=0.18, left=0.085, right=0.985)

    # Panel a: Parameter footprint vs. quality at N=50
    style_axes(ax1)
    pe = S["pruning_efficiency"]
    pts = [
        ("MLP-DQN",        "#4B5563", "s", (162, 82.0)),
        ("Pruned-DQN-50%", "#7B8491", "s", (97,  83.5)),
        ("Pruned-DQN-70%", "#9CA3AF", "s", (66,  106.5)),
        ("Pruned-DQN-90%", "#B8BFC9", "s", (8,   80.5)),
        ("Seq2Seq-RL",     C_SEQ,     "v", (118, 62.0)),
        ("AeroGraph",      C_AERO,    "*", (118, 46.0)),
    ]
    px = [pe[k]["params"] / 1000.0 for k in ["MLP-DQN", "Pruned-DQN-50%", "Pruned-DQN-70%", "Pruned-DQN-90%"]]
    py = [pe[k]["N50"]["weighted_energy_J"] / 1000.0 for k in ["MLP-DQN", "Pruned-DQN-50%", "Pruned-DQN-70%", "Pruned-DQN-90%"]]
    ax1.plot(px, py, color=C_NEUT, ls="--", lw=0.85, zorder=2)

    for name, col, mk, (tx, ty) in pts:
        pk = pe[name]["params"] / 1000.0
        e50 = pe[name]["N50"]["weighted_energy_J"] / 1000.0
        msize = 115 if mk == "*" else 42
        ax1.scatter([pk], [e50], color=col, marker=mk, s=msize,
                    edgecolors="#1F2937", linewidths=0.35, zorder=5)
        short = name.replace("Pruned-DQN-", "Pruned ")
        tcol = C_AERO_T if name == "AeroGraph" else (C_SEQ_T if name == "Seq2Seq-RL" else SUB_INK)
        acol = C_AERO if name == "AeroGraph" else "#9CA3AF"
        ax1.annotate(
            f"{short}\n({pk:.1f}k, {e50:.1f})",
            xy=(pk, e50), xytext=(tx, ty),
            fontsize=6.3, color=tcol,
            fontweight="bold" if name == "AeroGraph" else "normal",
            arrowprops=dict(arrowstyle="-", color=acol, lw=0.60, shrinkA=1, shrinkB=4),
        )

    ax1.set_xlabel("Model parameters (thousands)")
    ax1.set_ylabel(r"Energy cost at $N=50$ (kJ-eq)")
    add_panel_label(ax1, "a", r"Footprint vs. quality ($N = 50$)", x=-0.16, y=1.06)
    ax1.set_xlim(0, 238)
    ax1.set_ylim(42, 117)

    # Panel b: Optimality gap on N=30 (Ref: 40.55 kJ-eq)
    style_axes(ax2)
    gaps = S["optimality_gap_N30"]
    gap_items = [
        ("AeroGraph+2opt",      C_AERO2),
        ("AeroGraph",           C_AERO),
        ("Seq2Seq-RL",          C_SEQ),
        ("ACO-Joint",           C_ACO),
        ("K-means-Repair+2opt", C_KM),
        ("Greedy+2opt",         C_GREEDY),
    ]
    labels = [g[0].replace("K-means-Repair+2opt", "K-means-Rep\n+2opt") for g in gap_items]
    gvals = [gaps[g[0]] for g in gap_items]
    gcols = [g[1] for g in gap_items]

    y = np.arange(len(gap_items))
    bars = ax2.barh(y, gvals, height=0.56, color=gcols, edgecolor="none", zorder=3)
    ax2.invert_yaxis()
    for idx, (bar, v) in enumerate(zip(bars, gvals)):
        tcol = C_AERO2 if idx == 0 else (C_AERO_T if idx == 1 else INK)
        ax2.text(
            v + 0.55, bar.get_y() + bar.get_height() / 2.0,
            f"+{v:.2f}%",
            ha="left", va="center", fontsize=6.9,
            fontweight="bold" if idx < 2 else "normal",
            color=tcol,
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.0)
    ax2.set_xlabel("Optimality gap vs. Offline-ILS (%)")
    add_panel_label(ax2, "b", r"Optimality gap on $N=30$ (ref: $40.55\,$kJ-eq)", x=-0.26, y=1.06)
    ax2.set_xlim(0, 29.5)

    save_fig(fig, "fig6_efficiency")


def main():
    with open(RESULTS_JSON) as f:
        S = json.load(f)
    plot_fig1_framework()
    plot_fig2_trajectories(S)
    plot_fig3_scaling(S)
    plot_fig4_robustness(S)
    plot_fig5_ablation(S)
    plot_fig6_efficiency(S)
    print("Regenerated all 6 AFG-compliant vector figures cleanly.")


if __name__ == "__main__":
    main()
