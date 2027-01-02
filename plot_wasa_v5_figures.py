"""Regenerate the five LNCS vector figures at their final print width."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib.ticker import NullLocator

from build_paper import FIGURES, RELEASE_DATE
from figure_data import A, G, S, STAGES
from publication_checks import figure_receipt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper" / "figures"
INK, TEXT, RULE = "#21343C", "#44545F", "#A0ADB3"
TEAL, BLUE, RUST, GRAY = "#116E69", "#4A6995", "#B16C43", "#727C84"
WIDTH = 12.2 / 2.54
STYLE = {
    "pdf.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "text.color": INK,
    "axes.labelcolor": TEXT,
    "axes.linewidth": 0.42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": RULE,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "xtick.labelsize": 6.7,
    "ytick.labelsize": 6.7,
    "xtick.major.width": 0.4,
    "ytick.major.width": 0.4,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "legend.frameon": False,
    "legend.fontsize": 6.6,
    "legend.borderpad": 0,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.3,
    "lines.markersize": 3.2,
    "lines.linewidth": 1.05,
    "lines.markeredgewidth": 0.55,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
}


def render_pdf(fig, stem):
    # Stable dimensions, embedded TrueType fonts and no machine timestamp.
    buf = BytesIO()
    fig.savefig(
        buf,
        format="pdf",
        metadata={
            "CreationDate": RELEASE_DATE,
            "Creator": "AeroGraph",
            "Title": stem.split("_", 1)[1].replace("_", " ").title(),
        },
    )
    plt.close(fig)
    return stem + ".pdf", buf.getvalue()


def panels(left, right, height=116):
    fig = plt.figure(figsize=(WIDTH, height / 72))
    a, b = (fig.add_axes([x, 20 / height, 0.402, (height - 49) / height]) for x in (0.077, 0.58))
    for x, title in zip((0.012, 0.516), (left, right)):
        fig.text(x, 1 - 2 / height, title, va="top", ha="left", weight="semibold", fontsize=7.35)
    return fig, a, b


def key(ax, labels, colors, markers, columns=None, line=True, loc=0.5, *, hollow=False):
    handles = [
        Line2D(
            [],
            [],
            marker=m,
            color=c,
            ls="-" if line else "None",
            markersize=3.3,
            markeredgecolor=c,
            markerfacecolor="white" if hollow else c,
        )
        for c, m in zip(colors, markers)
    ]
    ax.legend(
        handles,
        labels,
        ncol=columns or len(labels),
        loc="lower center",
        bbox_to_anchor=(loc, 1.045),
        borderaxespad=0,
        handlelength=1.25 if line else 0.8,
        columnspacing=1.0,
    )


def xlabel(ax, label):
    ax.set_xlabel(label, labelpad=1.6, fontsize=6.9)


def framework():
    # Detailed four-stage architecture schematic: Air-Ground encoder,
    # mean-pooled pointer rollouts, JPR+ (with Stop Insertion), and exact physics.
    fig = plt.figure(figsize=(WIDTH, 1.72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 346), ylim=(0, 124))
    ax.set_axis_off()

    def label(x, y, s, color=TEXT, size=6.2, weight="normal", ha="center"):
        ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=color, weight=weight)

    def line(points, color=RULE, lw=0.7, **kwargs):
        xx, yy = zip(*points)
        ax.plot(xx, yy, color=color, lw=lw, solid_capstyle="round", **kwargs)

    def arrow(p, q, color=TEXT):
        ax.add_patch(
            FancyArrowPatch(
                p, q, lw=0.72, mutation_scale=5.6, color=color, arrowstyle="-|>", shrinkA=0, shrinkB=0
            )
        )

    def dot(pt, color=TEAL, r=2.3, fill=None):
        ax.add_patch(Circle(pt, r, edgecolor=color, facecolor=fill or color, lw=0.7, zorder=4))

    def panel_box(x0, y0, w, h, title, accent=TEAL):
        ax.add_patch(
            Rectangle(
                (x0, y0), w, h, facecolor="#FAFBFB", edgecolor="#D3DCDE", lw=0.55, zorder=0
            )
        )
        ax.plot([x0, x0 + w], [y0 + h, y0 + h], color=accent, lw=1.25, zorder=2)
        label(x0 + w / 2, y0 + h - 8.5, title, INK, 6.45, "semibold")

    # Four balanced architectural stages across 346 pt LNCS width
    panel_box(2, 4, 80, 116, "1. Air–Ground GNN", TEAL)
    panel_box(92, 4, 74, 116, "2. Pointer Rollouts", BLUE)
    panel_box(176, 4, 92, 116, "3. Physics JPR+", TEAL)
    panel_box(278, 4, 66, 116, "4. Exact Physics", RUST)

    for x0, x1 in ((83.5, 90.5), (167.5, 174.5), (269.5, 276.5)):
        arrow((x0, 62), (x1, 62), TEXT)

    # Stage 1: Heterogeneous air-ground neighborhood
    center = (40, 52)
    air = (36, 90)
    pts = [(14, 46), (24, 66), (30, 38), (56, 68), (66, 48), (72, 60)]
    for i, j in ((0, 1), (0, 2), (3, 4), (3, 5), (4, 5)):
        line([pts[i], pts[j]], "#CAD3D5", 0.6)
    for p in pts[:-1]:
        line([p, center], TEAL, 0.78)
    for p in (pts[1], center, pts[3]):
        line([air, p], RUST, 0.8, ls=(0, (2, 1.8)))
    for p in pts:
        dot(p, TEAL, 2.05, "white")
    dot(center, TEAL, 2.8)
    ax.plot(*air, marker="D", ms=4.8, color=RUST, zorder=5)
    label(46, 90, "UAV", RUST, 6.1, "semibold", ha="left")
    label(42, 23, "Density-norm G2G", TEXT, 5.85)
    label(42, 12, "O(1) bounded msgs", TEAL, 5.85)

    # Stage 2: Mean-pooled pointer & K masked rollouts
    root = (101, 64)
    for i, (y, name) in enumerate(((88, "Greedy"), (64, "Best"), (40, "Samples"))):
        c = TEAL if i == 1 else GRAY
        path = [root, (113, y), (124, y + [0, 3, -3][i]), (134, y + [-2, 0, 2][i])]
        line(path, c, 1.15 if i == 1 else 0.65)
        for pt in path[1:]:
            dot(pt, c, 1.85, "white" if i != 1 else c)
        label(139, y, name, c, 5.9, "semibold" if i == 1 else "normal", ha="left")
    dot(root, INK, 2.0)
    label(129, 23, "Mean-pool context", TEXT, 5.85)
    label(129, 12, "Pick cheapest cover", BLUE, 5.85)

    # Stage 3: JPR+ with 4 operators (Prune, Merge, Swap, Insert)
    ops = ((91, "Prune"), (73, "2-to-1 Merge"), (55, "Battery-Swap"), (37, "Stop Insert"))
    for i, (y, action) in enumerate(ops):
        before, after = 188, 214
        if i < 3:
            dot((before - 4.5, y), GRAY, 1.85)
            dot((before + 4.5, y), RUST, 1.85)
        else:
            dot((before, y), GRAY, 1.85)
        arrow((196, y), (205, y), GRAY)
        if i == 0:
            dot((after - 3, y), GRAY, 1.85)
        elif i == 1:
            dot((after, y), TEAL, 1.95)
        elif i == 2:
            dot((after - 4, y), GRAY, 1.85)
            dot((after + 4, y + 2), TEAL, 1.95)
        else:
            dot((after - 4, y), GRAY, 1.85)
            dot((after + 4, y), TEAL, 1.95)
        label(224, y, action, TEAL if i == 3 else INK, 5.9, "semibold" if i == 3 else "normal", ha="left")
    label(222, 21, "2-opt before & after", TEXT, 5.85)
    label(222, 11, "Lifts stop-count cap", TEAL, 5.85)

    # Stage 4: Exact physics evaluator & deployment extensions
    items = [
        (90, "Cruise + hover", INK),
        (74, "+ w battery cost", INK),
        (56, "Urban LoS/NLoS", BLUE),
        (41, "3 NFZ detours", BLUE),
        (25, "Multi-UAV sectors", TEAL),
    ]
    for y, txt, col in items:
        label(311, y, txt, col, 5.85, "normal")
    label(311, 11, "100% cover guard", RUST, 5.85, "semibold")
    return render_pdf(fig, "fig1_framework")

def scaling(data):
    fig, left, right = panels("(a)  Cost minus KM grid (kJ-eq)", "(b)  CPU time (s)")
    sizes = sorted(data, key=int)
    xs = np.arange(len(sizes))
    styles = [(A, TEAL, "o"), (G, RUST, "s"), (S, BLUE, "^")]
    left.axhline(0, color=RULE, lw=0.5, ls=(0, (3, 2)))
    for j, (model, c, m) in enumerate(styles):
        means = [data[n][model]["gap_kJ_eq"] for n in sizes]
        intervals = [data[n][model]["ci95_kJ_eq"] for n in sizes]
        times = [data[n][model]["cpu_s"] for n in sizes]
        bounds = np.array(intervals).T
        err = np.vstack((means - bounds[0], bounds[1] - means))
        left.errorbar(
            xs + (j - 1) * 0.22,
            means,
            yerr=err,
            fmt=m,
            color=c,
            capsize=1.20,
            elinewidth=0.7,
            ms=2.35,
            markerfacecolor="white",
            markeredgewidth=0.65,
        )
        # Dodge distinct methods within each categorical size on both panels.
        # Connecting the near-identical GAT and Seq times would mask one line.
        right.plot(xs + (j - 1.5) * 0.212, times, marker=m, color=c, ls="none")
    right.plot(
        xs + 1.5 * 0.212,
        [data[n]["grid_cpu_s"] for n in sizes],
        marker="D",
        color=GRAY,
        ms=2.7,
        ls="none",
    )
    # Standard linear scale for direct visual reading across all sizes.
    ticks = [0, 10, 20, 30]
    left.set(ylim=(-3.2, 33.5), yticks=ticks, yticklabels=[str(t) for t in ticks])
    right.set_yscale("log")
    right.margins(y=0.12)
    right.yaxis.set_minor_locator(NullLocator())
    low, high = right.get_ylim()
    ticks = [10.0**k for k in range(-4, 6) if low < 10**k < high]
    right.set(yticks=ticks, yticklabels=[f"{v:g}" for v in ticks])
    for ax in (left, right):
        ax.set(xlim=(-0.55, 5.55), xticks=xs, xticklabels=sizes)
        xlabel(ax, "Sensors")
    key(left, ["Aero", "GAT", "Seq"], [TEAL, RUST, BLUE], ["o", "s", "^"], line=False, hollow=True)
    key(
        right,
        ["Aero", "GAT", "Seq", "Grid"],
        [TEAL, RUST, BLUE, GRAY],
        ["o", "s", "^", "D"],
        line=False,
    )
    return render_pdf(fig, "fig2_scaling")


def stages_panel(left, operators):
    xx = np.arange(5)
    for label, c, off in (("uniform", TEAL, -0.18), ("clustered", BLUE, 0.18)):
        d = operators[label]
        savings = [d[stage] for stage in STAGES]
        if not all(0 <= x < 11 for x in savings):
            raise ValueError("update figure 3 limits for new results")
        left.bar(xx + off, savings, width=0.30, color=c)
    left.set(
        xlim=(-0.55, 4.55),
        ylim=(0, 11),
        yticks=[0, 2, 4, 6, 8, 10],
        xticks=xx,
        xticklabels=["2-opt", "Prune", "Merge", "Swap", "16 starts"],
    )
    key(left, ["Uniform", "Clustered"], [TEAL, BLUE], ["s", "s"], line=False)
    xlabel(left, "Cumulative refinement")


def lifetime(operators, matched):
    fig, left, right = panels("(a)  Saving over greedy (%)", "(b)  Surviving sensors (%)")
    stages_panel(left, operators)
    for name, c, m, ls in (
        ("aero", TEAL, "o", "-"),
        ("km", RUST, "s", "--"),
        ("aero_raw_score", BLUE, "^", ":"),
    ):
        curve = matched[name]
        right.plot(
            np.arange(1, len(curve) + 1),
            curve,
            color=c,
            marker=m,
            ls=ls,
            markevery=[14, 19, 29, 39],
            ms=2.7,
            label={"aero": "Aero", "km": "K-means", "aero_raw_score": "Raw score"}[name],
        )
    right.set(
        xlim=(0, 41.3), ylim=(0, 107), xticks=[1, 10, 20, 30, 40], yticks=[0, 25, 50, 75, 100]
    )
    right.legend(
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.48, 1.045),
        borderaxespad=0,
        handlelength=1.4,
        columnspacing=0.95,
    )
    xlabel(right, "Completed rounds")
    return render_pdf(fig, "fig3_tts_lifetime")


def ablation(pooling, population):
    fig, left, right = panels("(a)  Greedy cost (kJ-eq)", "(b)  First-message RMSE", height=122)
    sizes = sorted(pooling, key=int)
    labels = ("MMM", "SMM", "MSM", "MMS", "SSM", "SMS", "MSS", "SSS")
    values = np.array([[pooling[n][label] for n in sizes] for label in labels])
    # Per-size shading aids within-column comparisons. Draw each tile as a
    # PDF rectangle so the numerical table remains searchable and vector-only.
    lo = values.min(axis=0)
    scale = (values - lo) / np.maximum(values.max(axis=0) - lo, 1e-9)
    for (row, col), val in np.ndenumerate(values):
        color = np.array([0.96, 0.97, 0.97]) - scale[row, col] * np.array([0.28, 0.15, 0.16])
        left.add_patch(Rectangle((col - 0.48, row - 0.47), 0.96, 0.94, color=color, linewidth=0))
        left.text(col, row, f"{val:.1f}", ha="center", va="center", color=INK, fontsize=6.35)
    left.set(
        xlim=(-0.5, len(sizes) - 0.5),
        ylim=(len(labels) - 0.5, -0.5),
        xticks=range(len(sizes)),
        xticklabels=sizes,
        yticks=range(len(labels)),
        yticklabels=labels,
    )
    for spine in left.spines.values():
        spine.set_visible(False)
    left.tick_params(length=0, pad=2, labelsize=6.45)
    left.tick_params(axis="x", pad=4, labelsize=6.7)
    left.set_position((0.084, 20 / 122, 0.396, 85 / 122))
    right.set_position((0.58, 20 / 122, 0.402, 73 / 122))
    xlabel(left, "Sensors")
    locations = [("center", TEAL, "o"), ("corner", BLUE, "^")]
    sizes = sorted(population["center"], key=int)
    xs = np.arange(len(sizes))
    # The marker is pooled RMSE. Whiskers show the actual five-seed range.
    # Keep positions distinct at sizes where the two ranges overlap.
    for i, (location, color, marker) in enumerate(locations):
        series = population[location]
        error = np.array([series[n]["rmse"] for n in sizes])
        low = np.array([series[n]["min"] for n in sizes])
        high = np.array([series[n]["max"] for n in sizes])
        if low.min() <= 0.041 or high.max() >= 0.74:
            raise ValueError("update figure 4 limits for new results")
        span = np.vstack([error - low, high - error])
        right.errorbar(
            xs + (i - 0.5) * 0.27,
            error,
            yerr=span,
            fmt=marker,
            color=color,
            ms=2.25,
            capsize=1.75,
            elinewidth=0.75,
        )
    ticks = [0.05, 0.1, 0.2, 0.5]
    right.set_yscale("log")
    right.yaxis.set_minor_locator(NullLocator())
    right.set(
        xlim=(-0.55, len(xs) - 0.45),
        xticks=xs,
        xticklabels=sizes,
        ylim=(0.041, 0.74),
        yticks=ticks,
        yticklabels=[str(t) for t in ticks],
    )
    key(right, ["Center", "Corner"], [TEAL, BLUE], ["o", "^"], line=False)
    xlabel(right, "Sensors")
    return render_pdf(fig, "fig4_ablation_sens")


def urban_fleet(urban, multi):
    fig, left, right = panels("(a)  Urban saving (kJ-eq)", "(b)  Fleet saving vs KM (%)")
    left.axvline(0, color=RULE, lw=0.5, ls=(0, (3, 2)))
    names = ["grid", "fixed"]
    groups = [np.asarray(urban[name]["by_layout"]) for name in names]
    lo, hi = np.min(groups), np.max(groups)
    margin = max(0.4, 0.05 * (hi - lo))
    bound = min(0, lo) - margin, max(0, hi) + margin
    step = 2.25 * (bound[1] - bound[0]) / (left.get_position().width * WIDTH * 72)
    for y, diffs in enumerate(groups):
        # Points retain their exact horizontal coordinates. Use a new lane only
        # when earlier observations would overlap, leaving the CI its own band.
        xs = np.sort(diffs)
        last, offsets = [], []
        for x in xs:
            lane = next((j for j, end in enumerate(last) if x - end > step), len(last))
            if lane == len(last):
                last.append(x)
            last[lane] = x
            offsets.append((lane + 1) // 2 * (1 if lane % 2 else -1))
        gap = min(0.080, 0.30 / max(1, max(map(abs, offsets))))
        diameter = min(2.0, gap * left.get_position().height * 116 / 2.13 * 0.95)
        yy = y + 0.17 + gap * np.asarray(offsets)
        left.scatter(xs, yy, s=diameter**2, color="#8197AB", linewidths=0)
        lo, hi = urban[names[y]]["ci95"]
        mid = urban[names[y]]["mean"]
        left.errorbar(
            mid,
            y - 0.265,
            xerr=[[mid - lo], [hi - mid]],
            color=TEAL,
            fmt="D",
            capsize=1.75,
            elinewidth=1,
            ms=2.45,
        )
    left.set(
        xlim=bound,
        ylim=(-0.47, 1.66),
        yticks=[0.08, 1.08],
        yticklabels=["Grid", "Fixed"],
    )
    left.tick_params(axis="y", length=0, pad=4)
    left.locator_params(axis="x", nbins=5)
    xlabel(left, "K-means minus AeroGraph")
    keys = [
        Line2D([], [], marker="o", color="#8297AB", ls="none", ms=2.7),
        Line2D([], [], marker="D", color=TEAL, lw=1, ms=2.9),
    ]
    left.legend(
        keys,
        ["Topology", "Mean and 95% CI"],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.50, 1.045),
        handlelength=1.45,
        borderaxespad=0,
    )
    xpos = np.arange(6)
    groups = [multi[f"{n}_{m}"] for n in ("200", "300") for m in (2, 3, 4)]
    limits = []
    # One bar above and one below the same baseline. Require opposite
    # directions to prevent silently hiding a series after a new experiment.
    if any(row["cost"] * row["makespan"] >= 0 for row in groups):
        raise ValueError("use grouped bars for same-sign fleet effects")
    for field, color in (("cost", RUST), ("makespan", TEAL)):
        delta = np.array([b[field] for b in groups])
        limits.extend(delta)
        right.bar(xpos, delta, width=0.46, color=color, zorder=2)
    right.axhline(0, color=TEXT, lw=0.45, zorder=3)
    right.axvline(2.5, color="#BBC6C9", lw=0.4, ls=(0, (3, 3)))
    step = 4
    low = step * np.floor(min(limits) / step)
    high = step * np.ceil(max(limits) / step)
    right.set(
        xlim=(-0.5, 5.5),
        ylim=(low - 1, high + 0.7),
        yticks=np.arange(low, high + 1, step),
        xticks=xpos,
        xticklabels=["2", "3", "4"] * 2,
    )
    for x, s in ((0.25, "200 sensors"), (0.75, "300 sensors")):
        right.text(
            x, -0.185, s, ha="center", va="top", transform=right.transAxes, color=TEXT, fontsize=6.7
        )
    key(right, ["Total cost", "Makespan"], [RUST, TEAL], ["s", "s"], line=False)
    return render_pdf(fig, "fig5_realistic_multiuav")


def main():
    OUT.mkdir(exist_ok=True)
    results = ROOT / "results"
    series = (results / "wasa_figure_data.json").read_bytes()
    data = json.loads(series)
    # Collect a complete new set in memory. A missing plot must not silently
    # reuse an older PDF that happens to be in the output directory.
    with plt.rc_context(STYLE):
        pdfs = dict(
            [
                framework(),
                scaling(data["fig2"]),
                lifetime(data["fig3"]["savings_pct"], data["fig3"]["survival_pct"]),
                ablation(data["fig4"]["greedy_kJ_eq"], data["fig4"]["first_message"]),
                urban_fleet(data["fig5"]["urban_saving_kJ_eq"], data["fig5"]["fleet_saving_pct"]),
            ]
        )
    if set(pdfs) != {stem + ".pdf" for stem in FIGURES}:
        raise ValueError("incomplete set of rendered figures")
    record = figure_receipt(ROOT, pdfs, series)
    for name, contents in pdfs.items():
        (OUT / name).write_bytes(contents)
    (results / "wasa_figure_render.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
