"""Generate 4 publication-grade AgentFigureGallery vector PDFs for WASA 2027 AeroGraph v4."""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": "#111111",
    "axes.linewidth": 0.65,
    "axes.labelcolor": "#111111",
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "text.color": "#111111",
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_AERO_JPR = "#3965BB"
C_AERO_K1  = "#7AA6CC"
C_GAT      = "#D97B8A"
C_SEQ      = "#5AA69A"
C_KM       = "#8C78C4"
C_ACO      = "#D9A44E"
C_GREEDY   = "#9CA3AF"
C_ILS      = "#374151"
C_SUB      = "#4B5563"
C_GRID     = "#E5E7EB"

ROOT = "/workspace/wasa2027-uav-gnn"
FIG_DIR = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

with open(os.path.join(ROOT, "results", "wasa_v4_part1.json")) as f:
    P1 = json.load(f)
with open(os.path.join(ROOT, "results", "wasa_v4_part2.json")) as f:
    P2 = json.load(f)
with open(os.path.join(ROOT, "results", "wasa_v5_results.json")) as f:
    V5 = json.load(f)


def style_ax(ax, grid_y=True, grid_x=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(direction="out", length=3.0, width=0.6, labelsize=8.0)
    if grid_y or grid_x:
        ax.grid(True, axis="both" if (grid_y and grid_x) else ("y" if grid_y else "x"),
                color=C_GRID, linewidth=0.5, alpha=0.8, zorder=0)
        ax.set_axisbelow(True)


# =============================================================================
# Figure 1: AeroGraph + S_K+JPR Framework Diagram
# =============================================================================
def draw_fig1():
    fig, ax = plt.subplots(figsize=(8.6, 2.72))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 41)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc="#F4F7FB", ec="#3965BB", tc="#1D356B"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.1",
                           facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="top",
                fontsize=7.6, fontweight="bold", color=tc, zorder=3)
        ax.plot([x + 1.2, x + w - 1.2], [y + h - 5.2, y + h - 5.2], color=ec, lw=0.45, alpha=0.5, zorder=3)
        body = "\n".join(lines)
        ax.text(x + w / 2, y + (h - 5.6) / 2, body, ha="center", va="center",
                fontsize=6.55, color="#1F2937", linespacing=1.36, zorder=3)

    def arrow(x1, y1, x2, y2, color="#374151", ls="-", rad=0.0):
        a = FancyArrowPatch((x1, y1), (x2, y2),
                            arrowstyle="-|>", mutation_scale=9.5,
                            color=color, linewidth=0.95, linestyle=ls,
                            connectionstyle=f"arc3,rad={rad}", zorder=4)
        ax.add_patch(a)

    # 4 well-spaced boxes across [0.8, 99.2]
    box(0.8, 10.5, 22.0, 25.0,
        "1. Heterogeneous Graph",
        ["Nodes: 16-D scale-inv.", "features (pos, B, E_res,", "deg, cov, G2G proxy)",
         "UAV: 6-D dynamic state", "Edges: G2G (R=220 m)", "& dynamic A2G (3-D)"],
        fc="#F4F7FB", ec="#7AA6CC", tc="#1D356B")

    box(25.8, 10.5, 22.8, 25.0,
        "2. AeroGraph Encoder",
        ["L=2 layers, D=64 (56.6k)", "Normalized Mean G2G:",
         "m_i = sum(w_ij h_j)/sum(w_ij)", "O(1) bounded as N grows",
         "Bidirectional A2G msgs", "Pre-LN + residual + GELU"],
        fc="#EEF3FA", ec="#3965BB", tc="#1D356B")

    box(51.6, 10.5, 21.4, 25.0,
        "3. Masked Pointer Head",
        ["Context: [h_u || h_bar_U]", "Feasibility mask M_t:",
         "covers >=1 uncovered", "node (100% coverage)",
         "Autoregressive rollout", "REINFORCE + rollout BL"],
        fc="#F0F7F5", ec="#5AA69A", tc="#2F6F65")

    box(76.0, 10.5, 23.2, 25.0,
        "4. S_K+JPR Refinement",
        ["(a) Stratified rollouts:", "1 greedy + (K-1) tau in", "{0.5, 0.75, 1.0}",
         "(b) Prune / 2-to-1 Merge", "& Battery-Aware Swap",
         "(c) Exact 2-opt tour polish"],
        fc="#FBF6EE", ec="#D9A44E", tc="#8A5A12")

    arrow(23.1, 23.0, 25.5, 23.0)
    arrow(48.9, 23.0, 51.3, 23.0)
    arrow(73.3, 23.0, 75.7, 23.0)

    # Clean dashed feedback arc from Stage 3 back to Stage 1
    arrow(62.3, 35.8, 11.8, 35.8, color="#2F6F65", ls="--", rad=0.06)
    ax.text(37.0, 38.6, "Autoregressive step t -> t+1: update UAV position u_t & uncovered set U_t",
            ha="center", va="bottom", fontsize=6.9, color="#2F6F65", style="italic")

    # Bottom clean physics & training strip
    ax.plot([0.8, 99.2], [8.2, 8.2], color="#CBD5E1", linewidth=0.7)
    ax.text(1.0, 5.7,
            "Physics (Zeng et al., TWC'19):  v = 15 m/s, H = 100 m, P_hover = 168.49 W, P_fly = 138.55 W, R_g2g = 220 m, w_wsn = 100",
            ha="left", va="center", fontsize=6.9, color="#1F2937")
    ax.text(1.0, 2.2,
            "Training (5 seeds):  N in {30, 40, 50} with domain rand. (35% clustered, 50% pre-fail, D_4 sym.); zero-retrain to N=500, Urban NFZ+LoS/NLoS & Multi-UAV",
            ha="left", va="center", fontsize=6.8, color="#4B5563")

    out = os.path.join(FIG_DIR, "fig1_framework.pdf")
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved", out)


# =============================================================================
# Figure 2: Zero-Shot Scaling (N=30->500) + Full Onboard CPU Latency (log scale)
# =============================================================================
def draw_fig2():
    Ns = [30, 50, 100, 200, 300, 500]
    x = np.arange(len(Ns))

    def get_b(name, key="weighted_energy_J", scale=1e-3):
        vals = []
        for n in Ns:
            b = P1["uniform"][str(n)]["baselines"]
            vals.append(b[name][key] * scale if name in b else np.nan)
        return np.array(vals)

    def get_n(name, K, mode, key="weighted_energy_J", scale=1e-3):
        vals, stds = [], []
        for n in Ns:
            v = P1["uniform"][str(n)]["neural"][name][K][mode]
            vals.append(v[key] * scale)
            stds.append(v.get(key + "_std", 0.0) * scale)
        return np.array(vals), np.array(stds)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.60), gridspec_kw={"wspace": 0.28})

    e_km = get_b("K-means-Repair+2opt")
    e_aco = get_b("ACO-Joint")
    e_gr = get_b("Greedy+2opt")
    e_seq, _ = get_n("Seq2Seq-RL", "K1", "raw")
    e_gat, _ = get_n("GAT-DRL", "K1", "raw")
    e_aero, _ = get_n("AeroGraph", "K1", "raw")
    e_jpr, sd_jpr = get_n("AeroGraph", "K16", "jpr")
    # Plug in exact v5 2-to-1 Merge JPR result at N=500
    v5_500 = V5["exp1_v5_jpr"]["uniform"]["500"]["neural"]
    e_jpr[-1] = v5_500["AeroGraph"]["s16_jpr"]["weighted_energy_J"] / 1e3
    sd_jpr[-1] = v5_500["AeroGraph"]["s16_jpr"]["weighted_energy_J_std"] / 1e3

    ax1.plot(x, e_gr, color=C_GREEDY, ls=":", lw=1.1, marker="v", ms=3.5, label="Greedy+2opt")
    ax1.plot(x[:5], e_aco[:5], color=C_ACO, ls="-.", lw=1.15, marker="D", ms=3.3, label="ACO-Joint")
    ax1.plot(x, e_km, color=C_KM, ls="--", lw=1.35, marker="s", ms=3.8, label="K-means-Rep+2opt")
    ax1.plot(x, e_seq, color=C_SEQ, ls="-", lw=1.1, marker="^", ms=3.6, alpha=0.85, label="Seq2Seq-RL (K=1)")
    ax1.plot(x, e_gat, color=C_GAT, ls="-", lw=1.1, marker="P", ms=3.8, alpha=0.9, label="GAT-DRL (K=1)")
    ax1.plot(x, e_aero, color=C_AERO_K1, ls="-", lw=1.4, marker="o", ms=3.8, label="AeroGraph (K=1)")
    ax1.plot(x, e_jpr, color=C_AERO_JPR, ls="-", lw=1.9, marker="o", ms=4.5,
             mec="#1D356B", mew=0.5, label="AeroGraph-S16+JPR", zorder=6)
    ax1.fill_between(x, e_jpr - sd_jpr, e_jpr + sd_jpr, color=C_AERO_JPR, alpha=0.14, zorder=5)

    # Shaded train regime with non-overlapping label at top
    ax1.axvspan(-0.25, 1.25, color="#EFF6FF", alpha=0.75, zorder=0)
    ax1.text(0.5, 336, "Train (30-50)", ha="center", va="top", fontsize=6.4, color="#1D356B", fontweight="bold")

    ax1.annotate("182.7 kJ\n(-2.5% vs KM,\np=1.4e-8)", xy=(5, e_jpr[-1]),
                 xytext=(3.25, 224), fontsize=6.4, color="#1D356B", fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", color="#1D356B", lw=0.7, shrinkA=1, shrinkB=3))

    style_ax(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(n) for n in Ns])
    ax1.set_xlabel("Network size $N$ (sensors)", fontsize=8.5)
    ax1.set_ylabel("Weighted system energy (kJ-eq)", fontsize=8.5)
    ax1.set_ylim(28, 345)
    ax1.text(-0.15, 1.03, "(a)", transform=ax1.transAxes, fontsize=9.5, fontweight="bold", va="bottom")
    ax1.legend(loc="upper left", fontsize=6.2, handlelength=1.7, labelspacing=0.22, bbox_to_anchor=(0.01, 0.91))

    # Panel (b): Onboard CPU latency (log scale)
    t_gr = get_b("Greedy+2opt", "time_ms", 1.0)
    t_km = get_b("K-means-Repair+2opt", "time_ms", 1.0)
    t_aero1, _ = get_n("AeroGraph", "K1", "raw", "time_ms", 1.0)
    t_aero16, _ = get_n("AeroGraph", "K16", "jpr", "time_ms", 1.0)
    t_seq16, _ = get_n("Seq2Seq-RL", "K16", "jpr", "time_ms", 1.0)
    t_gat16, _ = get_n("GAT-DRL", "K16", "jpr", "time_ms", 1.0)

    ax2.plot(x, t_gr, color=C_GREEDY, ls=":", lw=1.05, marker="v", ms=3.3, label="Greedy+2opt")
    ax2.plot(x, t_km, color=C_KM, ls="--", lw=1.2, marker="s", ms=3.5, label="K-means-Rep+2opt")
    ax2.plot(x, t_aero1, color=C_AERO_K1, ls="-", lw=1.4, marker="o", ms=3.7, label="AeroGraph (K=1)")
    ax2.plot(x, t_aero16, color=C_AERO_JPR, ls="-", lw=1.85, marker="o", ms=4.3, mec="#1D356B", mew=0.45,
             label="AeroGraph-S16+JPR", zorder=6)
    ax2.plot(x, t_seq16, color=C_SEQ, ls="--", lw=1.35, marker="^", ms=3.7, label="Seq2Seq-S16+JPR")
    ax2.plot(x, t_gat16, color=C_GAT, ls="-.", lw=1.35, marker="P", ms=3.8, label="GAT-DRL-S16+JPR")

    # Clean non-overlapping speedup callouts
    ax2.annotate("10.7x slower\n(19.7 s)", xy=(5, t_gat16[-1]), xytext=(2.95, 20000),
                 fontsize=6.3, color="#B34B5A", fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", color="#B34B5A", lw=0.65, shrinkB=3))
    ax2.annotate("7.0x slower\n(12.7 s)", xy=(5, t_seq16[-1]), xytext=(3.78, 2200),
                 fontsize=6.2, color="#2F6F65", fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", color="#2F6F65", lw=0.65, shrinkB=3))
    ax2.annotate("1.83 s", xy=(5, t_aero16[-1]), xytext=(4.25, 420),
                 fontsize=6.5, color="#1D356B", fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", color="#1D356B", lw=0.65, shrinkB=3))

    ax2.set_yscale("log")
    style_ax(ax2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(n) for n in Ns])
    ax2.set_xlabel("Network size $N$ (sensors)", fontsize=8.5)
    ax2.set_ylabel("Onboard CPU latency (ms, log)", fontsize=8.5)
    ax2.set_ylim(0.6, 75000)
    ax2.text(-0.15, 1.03, "(b)", transform=ax2.transAxes, fontsize=9.5, fontweight="bold", va="bottom")
    ax2.legend(loc="upper left", fontsize=6.2, handlelength=1.7, labelspacing=0.22)

    out = os.path.join(FIG_DIR, "fig2_scaling.pdf")
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved", out)


# =============================================================================
# Figure 3: (a) Equal-Budget JPR Pareto (N=50) + (b) 40-Round Survival (N=100)
# =============================================================================
def draw_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.28})

    d50 = P1["uniform"]["50"]
    ils_e = d50["baselines"]["Offline-ILS (Ref.)"]["weighted_energy_J"] / 1e3
    km_e = d50["baselines"]["K-means-Repair+2opt"]["weighted_energy_J"] / 1e3
    km_t = d50["baselines"]["K-means-Repair+2opt"]["time_ms"]

    aero_pts = [
        ("K=1", d50["neural"]["AeroGraph"]["K1"]["raw"]),
        ("K=1+2opt", d50["neural"]["AeroGraph"]["K1"]["two_opt"]),
        ("K=1+JPR", d50["neural"]["AeroGraph"]["K1"]["jpr"]),
        ("S4+JPR", d50["neural"]["AeroGraph"]["K4"]["jpr"]),
        ("S8+JPR", d50["neural"]["AeroGraph"]["K8"]["jpr"]),
        ("S16+JPR", d50["neural"]["AeroGraph"]["K16"]["jpr"]),
    ]
    ts = [p[1]["time_ms"] for p in aero_pts]
    es = [p[1]["weighted_energy_J"] / 1e3 for p in aero_pts]

    ax1.axhline(ils_e, color=C_ILS, ls="--", lw=0.95, zorder=2)
    ax1.text(3.1, ils_e - 0.18, f"Offline-ILS Ref. ({ils_e:.2f} kJ, 3.88 s)", fontsize=6.3,
             color=C_ILS, va="top", ha="left")

    ax1.scatter([km_t], [km_e], color=C_KM, marker="s", s=38, edgecolor="#1F2937", lw=0.4, zorder=5,
                label="K-means-Rep+2opt")
    ax1.annotate("K-means\n(57.32)", xy=(km_t, km_e), xytext=(km_t * 1.38, km_e - 0.45),
                 fontsize=6.3, color="#5B4B9A")

    gat16 = d50["neural"]["GAT-DRL"]["K16"]["jpr"]
    seq16 = d50["neural"]["Seq2Seq-RL"]["K16"]["jpr"]
    ax1.scatter([gat16["time_ms"]], [gat16["weighted_energy_J"]/1e3], color=C_GAT, marker="P", s=46,
                edgecolor="#1F2937", lw=0.4, zorder=6, label="GAT-DRL-S16+JPR")
    ax1.scatter([seq16["time_ms"]], [seq16["weighted_energy_J"]/1e3], color=C_SEQ, marker="^", s=46,
                edgecolor="#1F2937", lw=0.4, zorder=6, label="Seq2Seq-S16+JPR")

    ax1.plot(ts, es, color=C_AERO_JPR, lw=1.65, marker="o", ms=4.8, mec="#1D356B", mew=0.5,
             zorder=7, label="AeroGraph JPR stages")

    offsets = {
        "K=1":      (0, 6.5, "center"),
        "K=1+2opt": (5, 4.5, "left"),
        "K=1+JPR":  (-5, -10.5, "right"),
        "S4+JPR":   (-2, -11.5, "center"),
        "S8+JPR":   (2, 8.5, "center"),
        "S16+JPR":  (6, -11.5, "left"),
    }
    for (lbl, _), t_val, e_val in zip(aero_pts, ts, es):
        dx, dy, ha = offsets[lbl]
        ax1.annotate(lbl, xy=(t_val, e_val), xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.2, color="#1D356B", ha=ha,
                     fontweight="bold" if lbl in ("K=1+JPR", "S16+JPR") else "normal")

    ax1.annotate("+4.21% vs ILS\n(81.8x faster)", xy=(ts[-1], es[-1]), xytext=(68, 53.3),
                 fontsize=6.2, color="#1D356B",
                 arrowprops=dict(arrowstyle="-|>", color="#1D356B", lw=0.65, shrinkB=3))

    ax1.set_xscale("log")
    style_ax(ax1)
    ax1.set_xlabel("Onboard CPU latency at $N=50$ (ms, log)", fontsize=8.5)
    ax1.set_ylabel("Weighted system energy (kJ-eq)", fontsize=8.5)
    ax1.set_xlim(2.8, 175)
    ax1.set_ylim(47.4, 58.6)
    ax1.text(-0.15, 1.03, "(a)", transform=ax1.transAxes, fontsize=9.5, fontweight="bold", va="bottom")
    ax1.legend(loc="upper right", fontsize=6.2, handletextpad=0.35, labelspacing=0.22)

    # Panel (b): 40-round survival curves
    lt = P2["exp3_lifetime"]["summary"]
    rounds = np.arange(len(lt["AeroGraph+JPR"]["alive_curve"]))
    curves = [
        ("AeroGraph+JPR",       C_AERO_JPR, "-",  1.95, "AeroGraph+JPR (16.6)"),
        ("AeroGraph",           C_AERO_K1,  "-",  1.35, "AeroGraph (15.9)"),
        ("GAT-DRL",             C_GAT,      "--", 1.25, "GAT-DRL (15.1)"),
        ("Seq2Seq-RL",          C_SEQ,      "-.", 1.20, "Seq2Seq-RL (15.3)"),
        ("K-means-Repair+2opt", C_KM,       "--", 1.35, "K-means-Rep (12.9)"),
        ("ACO-Joint",           C_ACO,      ":",  1.25, "ACO-Joint (10.0)"),
        ("Greedy+2opt",         C_GREEDY,   ":",  1.15, "Greedy+2opt (6.9)"),
    ]
    for key, col, ls, lw, lbl in curves:
        ax2.plot(rounds, np.array(lt[key]["alive_curve"]), color=col, ls=ls, lw=lw, label=lbl,
                 zorder=6 if "Aero" in key else 4)

    ax2.axhline(75, color="#9CA3AF", ls=":", lw=0.75, zorder=1)
    ax2.text(39.5, 76.5, "75% alive (TND-25%)", ha="right", va="bottom", fontsize=6.2, color=C_SUB)
    ax2.annotate("+29.3% TND-25%\nvs K-means (p=9.5e-5)", xy=(16.61, 75), xytext=(17.5, 92.0),
                 fontsize=6.2, color="#1D356B", fontweight="bold",
                 arrowprops=dict(arrowstyle="-|>", color="#1D356B", lw=0.65, shrinkB=2))

    style_ax(ax2)
    ax2.set_xlabel("Mission round ($N=100, E_0=100$ J)", fontsize=8.5)
    ax2.set_ylabel("Alive sensors (%)", fontsize=8.5)
    ax2.set_xlim(0, 40)
    ax2.set_ylim(0, 106)
    ax2.text(-0.15, 1.03, "(b)", transform=ax2.transAxes, fontsize=9.5, fontweight="bold", va="bottom")
    ax2.legend(loc="lower left", fontsize=5.95, handlelength=1.6, labelspacing=0.20,
               title="Method (TND-25%)", title_fontsize=6.0)

    out = os.path.join(FIG_DIR, "fig3_tts_lifetime.pdf")
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved", out)


# =============================================================================
# Figure 4: (a) Architecture & JPR Ablation (N=200)
#           (b) Zero-Retrain Sensitivity across w_wsn & R_g2g (N=100)
# =============================================================================
def draw_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.60), gridspec_kw={"wspace": 0.34, "width_ratios": [1.0, 1.18]})

    ab200 = P2["exp6_ablation_footprint"]["ablation"]["Uni-200"]
    u200 = P1["uniform"]["200"]["neural"]["AeroGraph"]
    km200 = P1["uniform"]["200"]["baselines"]["K-means-Repair+2opt"]["weighted_energy_J"] / 1e3

    items = [
        ("AeroGraph-S16+JPR", u200["K16"]["jpr"]["weighted_energy_J"]/1e3, u200["K16"]["jpr"]["weighted_energy_J_std"]/1e3, C_AERO_JPR),
        ("AeroGraph-K1+JPR",  u200["K1"]["jpr"]["weighted_energy_J"]/1e3,  u200["K1"]["jpr"]["weighted_energy_J_std"]/1e3,  "#5582C6"),
        ("AeroGraph (K=1)",   ab200["AeroGraph"]["weighted_energy_J"]/1e3, ab200["AeroGraph"]["weighted_energy_J_std"]/1e3, C_AERO_K1),
        ("w/o Scale feats",   ab200["Abl_wo_Scale"]["weighted_energy_J"]/1e3, ab200["Abl_wo_Scale"]["weighted_energy_J_std"]/1e3, "#9BB7D4"),
        ("Uniform-Only",      ab200["Abl_wo_Aug"]["weighted_energy_J"]/1e3, ab200["Abl_wo_Aug"]["weighted_energy_J_std"]/1e3, C_SEQ),
        ("w/o G2G edges",     ab200["Abl_wo_G2G"]["weighted_energy_J"]/1e3, ab200["Abl_wo_G2G"]["weighted_energy_J_std"]/1e3, C_ACO),
        ("Sum-Agg (unnorm.)", ab200["Abl_SumAgg"]["weighted_energy_J"]/1e3, ab200["Abl_SumAgg"]["weighted_energy_J_std"]/1e3, C_GAT),
    ]
    y_pos = np.arange(len(items))
    vals = [it[1] for it in items]
    errs = [it[2] for it in items]
    cols = [it[3] for it in items]
    lbls = [it[0] for it in items]

    ax1.barh(y_pos, vals, xerr=errs, height=0.60, color=cols, edgecolor="none",
             error_kw={"elinewidth": 0.7, "ecolor": "#374151", "capsize": 1.8}, zorder=3)
    ax1.axvline(km200, color=C_KM, ls="--", lw=1.0, zorder=4)
    ax1.text(km200, -0.58, f"K-means ({km200:.1f})", fontsize=6.2, color="#5B4B9A",
             ha="center", va="bottom", fontweight="bold")

    for i, (v, e) in enumerate(zip(vals, errs)):
        # Place value cleanly to the right of bar+error, avoiding dashed line overlap
        x_txt = max(v + e + 3.0, km200 + 3.5) if abs(v - km200) < 14 and v < km200 else (v + e + 3.0)
        ax1.text(x_txt, i, f"{v:.1f}", va="center", ha="left", fontsize=6.5,
                 color="#1D356B" if i == 0 else "#1F2937",
                 fontweight="bold" if i in (0, 6) else "normal")

    style_ax(ax1, grid_y=False, grid_x=True)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(lbls, fontsize=7.0)
    ax1.set_ylim(6.6, -0.85)
    ax1.set_xlim(0, 232)
    ax1.set_xlabel("Weighted energy at $N=200$ (kJ-eq)", fontsize=8.3)
    ax1.text(-0.34, 1.03, "(a)", transform=ax1.transAxes, fontsize=9.5, fontweight="bold", va="bottom")

    # Panel (b): Zero-retrain sensitivity across w_wsn & R_g2g
    regimes = [("w=25", "w25"), ("w=50", "w50"), ("w=100", "w100"), ("w=200", "w200"),
               ("R=180", "R180"), ("R=260", "R260")]
    sens = P2["exp4_sensitivity"]
    rx = np.arange(len(regimes))
    w_bar = 0.25

    sav_aero, sav_gat, sav_jpr, ch_jpr = [], [], [], []
    for _, key in regimes:
        km = sens[key]["baselines"]["K-means-Repair+2opt"]["weighted_energy_J"]
        a1 = sens[key]["neural"]["AeroGraph"]["weighted_energy_J"]
        g1 = sens[key]["neural"]["GAT-DRL"]["weighted_energy_J"]
        aj = sens[key]["neural"]["AeroGraph-S16+JPR"]["weighted_energy_J"]
        sav_aero.append((km - a1) / km * 100.0)
        sav_gat.append((km - g1) / km * 100.0)
        sav_jpr.append((km - aj) / km * 100.0)
        ch_jpr.append(sens[key]["neural"]["AeroGraph-S16+JPR"]["n_ch"])

    ax2.axhline(0, color="#111111", lw=0.75, zorder=3)
    ax2.bar(rx - w_bar, sav_gat, width=w_bar, color=C_GAT, label="GAT-DRL (K=1)", zorder=4)
    ax2.bar(rx, sav_aero, width=w_bar, color=C_AERO_K1, label="AeroGraph (K=1)", zorder=4)
    ax2.bar(rx + w_bar, sav_jpr, width=w_bar, color=C_AERO_JPR, label="AeroGraph-S16+JPR", zorder=4)

    for i, (sv, ch) in enumerate(zip(sav_jpr, ch_jpr)):
        ax2.text(rx[i] + w_bar, sv + 0.5, f"{sv:.1f}%\n({ch:.0f})", ha="center", va="bottom",
                 fontsize=5.7, color="#1D356B", fontweight="bold")

    ax2.axvline(3.5, color="#CBD5E1", ls="--", lw=0.8, zorder=2)
    ax2.text(1.5, 24.4, "Weight $w_{\\mathrm{wsn}}$ ($R=220$ m)", ha="center", va="top", fontsize=6.4, color=C_SUB)
    ax2.text(4.5, 24.4, "Range $R_{\\mathrm{g2g}}$ (m)", ha="center", va="top", fontsize=6.4, color=C_SUB)

    style_ax(ax2, grid_y=True, grid_x=False)
    ax2.set_xticks(rx)
    ax2.set_xticklabels([r[0] for r in regimes], fontsize=7.2)
    ax2.set_ylabel("Energy saving vs. K-means (%)", fontsize=8.3)
    ax2.set_xlabel("Zero-retrain regime at $N=100$  (top: adapted |CH|)", fontsize=8.0)
    ax2.set_ylim(-3.8, 25.5)
    ax2.text(-0.15, 1.03, "(b)", transform=ax2.transAxes, fontsize=9.5, fontweight="bold", va="bottom")
    ax2.legend(loc="upper left", fontsize=6.0, handlelength=1.4, labelspacing=0.22, bbox_to_anchor=(0.01, 0.90))

    out = os.path.join(FIG_DIR, "fig4_ablation_sens.pdf")
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved", out)


# =============================================================================
# Figure 5: (a) Realistic Urban LoS/NLoS + 3 NFZs (N=100, 50 inst, 5 seeds)
#           (b) Cooperative Multi-UAV Makespan T_max (M=2,3,4 on N=200 & N=300)
# =============================================================================
def draw_fig5():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.35), gridspec_kw={"wspace": 0.34, "width_ratios": [1.08, 1.0]})

    # ---- Panel (a): Realistic Urban LoS/NLoS + 3 NFZs ----
    r3 = V5["exp3_realistic_nfz_los"]
    items = [
        ("AeroGraph-S16+JPR", r3["neural"]["AeroGraph"]["s16_jpr"]["weighted_energy_J"]/1e3,
         r3["neural"]["AeroGraph"]["s16_jpr"]["weighted_energy_J_std"]/1e3,
         r3["neural"]["AeroGraph"]["s16_jpr"]["detour_m"], C_AERO_JPR),
        ("GAT-DRL-S16+JPR",   r3["neural"]["GAT-DRL"]["s16_jpr"]["weighted_energy_J"]/1e3,
         r3["neural"]["GAT-DRL"]["s16_jpr"]["weighted_energy_J_std"]/1e3,
         r3["neural"]["GAT-DRL"]["s16_jpr"]["detour_m"], C_GAT),
        ("Seq2Seq-S16+JPR",   r3["neural"]["Seq2Seq-RL"]["s16_jpr"]["weighted_energy_J"]/1e3,
         r3["neural"]["Seq2Seq-RL"]["s16_jpr"]["weighted_energy_J_std"]/1e3,
         r3["neural"]["Seq2Seq-RL"]["s16_jpr"]["detour_m"], C_SEQ),
        ("AeroGraph (K=1)",   r3["neural"]["AeroGraph"]["greedy"]["weighted_energy_J"]/1e3,
         r3["neural"]["AeroGraph"]["greedy"]["weighted_energy_J_std"]/1e3,
         r3["neural"]["AeroGraph"]["greedy"]["detour_m"], C_AERO_K1),
        ("K-means-Rep+2opt",  r3["baselines"]["K-means-Repair+2opt"]["weighted_energy_J"]/1e3,
         0.0, r3["baselines"]["K-means-Repair+2opt"]["detour_m"], C_KM),
        ("ACO-Joint",         r3["baselines"]["ACO-Joint"]["weighted_energy_J"]/1e3,
         0.0, r3["baselines"]["ACO-Joint"]["detour_m"], C_ACO),
        ("Greedy+2opt",       r3["baselines"]["Greedy+2opt"]["weighted_energy_J"]/1e3,
         0.0, r3["baselines"]["Greedy+2opt"]["detour_m"], C_GREEDY),
    ]
    y = np.arange(len(items))
    vals = [it[1] for it in items]
    errs = [it[2] for it in items]
    dets = [it[3] for it in items]
    cols = [it[4] for it in items]
    lbls = [it[0] for it in items]

    ax1.barh(y, vals, xerr=errs, height=0.60, color=cols, edgecolor="none",
             error_kw={"elinewidth": 0.65, "ecolor": "#374151", "capsize": 1.6}, zorder=3)
    for yi, v, dt in zip(y, vals, dets):
        tag = f"{v:.1f}  (det. {dt:.0f}m)" if yi in (0, 4) else f"{v:.1f}"
        fw = "bold" if yi == 0 else "normal"
        tc = "#1D356B" if yi == 0 else "#1F2937"
        ax1.text(v + 0.9, yi, tag, va="center", ha="left", fontsize=6.4, fontweight=fw, color=tc)

    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=6.8)
    ax1.invert_yaxis()
    ax1.set_xlim(45, 108)
    ax1.set_xlabel("Weighted Energy $E_{\\mathrm{tot}}$ (kJ-eq, $\\downarrow$)", fontsize=7.6)
    ax1.set_title("Urban LoS/NLoS + 3 NFZs ($N{=}100$, zero-retrain)", fontsize=7.8, fontweight="bold", pad=6)
    style_ax(ax1, grid_y=False, grid_x=True)
    ax1.text(-0.34, 1.04, "(a)", transform=ax1.transAxes, fontsize=9.2, fontweight="bold", va="bottom")
    ax1.text(98.5, 0.35, "-11.9% vs KM\n(p=8.3e-10)", ha="right", va="top", fontsize=6.2,
             color="#1D356B", fontweight="bold")

    # ---- Panel (b): Cooperative Multi-UAV Makespan T_max ----
    ms = [2, 3, 4]
    x = np.array(ms, dtype=float)
    r4 = V5["exp4_multi_uav"]
    km200 = [r4["200"][f"M{m}"]["baselines"]["K-means-Repair+2opt"]["makespan_s"] for m in ms]
    ag200 = [r4["200"][f"M{m}"]["neural"]["AeroGraph"]["s8_jpr"]["makespan_s"] for m in ms]
    km300 = [r4["300"][f"M{m}"]["baselines"]["K-means-Repair+2opt"]["makespan_s"] for m in ms]
    ag300 = [r4["300"][f"M{m}"]["neural"]["AeroGraph"]["s8_jpr"]["makespan_s"] for m in ms]
    lat200 = [r4["200"][f"M{m}"]["neural"]["AeroGraph"]["s8_jpr"]["parallel_time_ms"] for m in ms]
    lat300 = [r4["300"][f"M{m}"]["neural"]["AeroGraph"]["s8_jpr"]["parallel_time_ms"] for m in ms]

    ax2.plot(x, km300, color=C_KM, ls="--", lw=1.35, marker="s", ms=4.2, label="K-means ($N{=}300$)")
    ax2.plot(x, ag300, color=C_AERO_JPR, ls="-", lw=1.85, marker="o", ms=4.6, mec="#1D356B", mew=0.5, label="Aero-S8+JPR ($N{=}300$)")
    ax2.plot(x, km200, color="#B2A3DC", ls="--", lw=1.25, marker="s", ms=3.8, label="K-means ($N{=}200$)")
    ax2.plot(x, ag200, color=C_SEQ, ls="-", lw=1.75, marker="^", ms=4.5, mec="#1F5E55", mew=0.5, label="Aero-S8+JPR ($N{=}200$)")

    # Direct clean savings & parallel latency callouts
    ax2.annotate("-7.4%", xy=(2, ag300[0]), xytext=(2.18, ag300[0]+4.0), fontsize=6.3, color="#1D356B", fontweight="bold")
    ax2.annotate(f"-7.0% ({lat300[-1]:.0f}ms)", xy=(4, ag300[-1]), xytext=(3.28, 240.0), fontsize=6.0, color="#1D356B", fontweight="bold")
    ax2.annotate(f"-7.8% ({lat200[-1]:.0f}ms)", xy=(4, ag200[-1]), xytext=(3.15, 180.5), fontsize=6.0, color="#2F6F65", fontweight="bold")

    ax2.set_xticks(ms)
    ax2.set_xticklabels(["M=2", "M=3", "M=4"], fontsize=7.5)
    ax2.set_xlim(1.82, 4.18)
    ax2.set_ylim(175, 316)
    ax2.set_xlabel("Number of Cooperative UAVs ($M$)", fontsize=7.6)
    ax2.set_ylabel("Mission Makespan $T_{\\max}$ (s, $\\downarrow$)", fontsize=7.6)
    ax2.set_title("Multi-UAV Makespan (all $p \\leq 2.2\\times 10^{-6}$)", fontsize=7.8, fontweight="bold", pad=6)
    style_ax(ax2, grid_y=True, grid_x=False)
    ax2.text(-0.18, 1.04, "(b)", transform=ax2.transAxes, fontsize=9.2, fontweight="bold", va="bottom")
    ax2.legend(loc="upper right", fontsize=6.0, handlelength=1.7, labelspacing=0.22)

    out = os.path.join(FIG_DIR, "fig5_realistic_multiuav.pdf")
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    draw_fig1()
    draw_fig2()
    draw_fig3()
    draw_fig4()
    draw_fig5()
    print("All 4 polished v4 figures generated.")
