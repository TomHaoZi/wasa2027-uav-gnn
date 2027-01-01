"""Paired uncertainty in cost ratios and fractions of a cost gap removed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paired_stats import BOOTSTRAP_SEED, DRAWS

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REPORT = ROOT / "docs" / "relative_effects.md"
SEEDS = list(range(5))
METHODS = ("AeroGraph", "GAT-DRL", "Seq2Seq-RL")


def load(key):
    return json.loads((RESULTS / f"wasa_{key}.json").read_text())


def percent(num, den):
    return float(100 * num / den) if den > 0 else None


def summarize(numerator, denominator, *, draws=DRAWS, seed=BOOTSTRAP_SEED):
    """Resample entire columns. Never drop a draw with a nonpositive denominator."""
    num, den = [np.asarray(x, dtype=float) for x in (numerator, denominator)]
    if (
        num.ndim != 2
        or num.shape != den.shape
        or num.shape[0] != len(SEEDS)
        or num.shape[1] < 2
        or not np.isfinite([num, den]).all()
        or draws < 1
    ):
        raise ValueError("expected finite paired matrices with five seed rows")
    x, y = num.mean(axis=0), den.mean(axis=0)
    ids = np.random.default_rng(seed).integers(len(x), size=(draws, len(x)))
    dx, dy = x[ids].mean(axis=1), y[ids].mean(axis=1)
    invalid = int(np.count_nonzero(dy <= 0))
    estimate = percent(x.mean(), y.mean())
    ci = None
    if not invalid and estimate is not None:
        ci = np.quantile(100 * dx / dy, [0.025, 0.975], method="linear").tolist()
    omitted = [
        percent(np.delete(num, s, axis=0).mean(), np.delete(den, s, axis=0).mean()) for s in SEEDS
    ]
    return {
        "numerator_by_layout_J": x.tolist(),
        "denominator_by_layout_J": y.tolist(),
        "mean_numerator_J": float(x.mean()),
        "mean_denominator_J": float(y.mean()),
        "effect_pct": estimate,
        "ci95_pct": ci,
        "smallest_draw_denominator_J": float(dy.min()),
        "nonpositive_denominator_draws": invalid,
        "omit_seed_pct": omitted,
        "omit_seed_range_pct": [min(omitted), max(omitted)] if None not in omitted else None,
    }


def calculate(stats, split):
    """Recover both terms from raw scores and match every additive contrast."""
    rows = {}

    def match(family, key, values):
        if values.shape != (len(SEEDS), 50):
            raise ValueError("unexpected pairing for " + family + "/" + key)
        if family == "factorial":
            size, label = key.split("_", 1)
            test = stats["tests"][family][size][label]
        else:
            test = stats["tests"][family][key]
        measured = split["design"][family][key]["original_by_layout"]
        np.testing.assert_allclose(values.mean(0), measured, rtol=1e-11, atol=1e-8)
        np.testing.assert_allclose(values.mean(1), test["by_seed"], rtol=1e-11, atol=1e-8)
        np.testing.assert_allclose(values.mean(), test["mean"], rtol=1e-11, atol=1e-8)
        return test

    def add(name, family, key, diff, base, *, closure=False):
        test = match(family, key, diff)
        if closure:
            # A common shift in the two stages would leave the change untouched
            # but would change the denominator and hence the reported percentage.
            prefix = key.removesuffix("change")
            match(family, prefix + "initial", base)
            match(family, prefix + "final", base + diff)
        rows[name] = {
            "kind": "gap_closed" if closure else "cost_change",
            "additive_contrast": family + "/" + key,
            "additive_p_holm": test["p_holm"],
            **summarize(-diff if closure else diff, base),
        }

    def raw(name):
        data = load(name)
        if data["seeds"] != SEEDS:
            raise ValueError("wrong seed order in " + name)
        return data

    def matrix(items, score):
        return np.asarray([[score(r) for r in group] for group in items], dtype=float)

    pointer = raw("pointer_ablation")["uniform"]["200"]
    mean = raw("ablation")["uniform"]["200"]
    if pointer["instance_seed0"] != mean["instance_seed0"]:
        raise ValueError("different pooling layouts")
    m = np.asarray(mean["mean"]["by_seed_and_instance_J"])
    p = np.asarray(pointer["pointer_sum"]["by_seed_and_instance_J"])
    add("Pointer sum vs. mean, 200", "factorial", "200_pointer", p - m, m)

    controls = raw("search_control")["scenes"]
    for case, label in (("uniform100", "uniform"), ("clustered100", "hotspots")):
        a, b = (
            np.asarray(controls[case][key]["by_seed_and_instance"]["refined_J"])
            for key in ("aero", "kmeans")
        )
        add(f"AeroGraph vs. fixed KM, 100 {label}", "control", case, a - b, b)
    grid = raw("count_control")["scenes"]["uniform500"]
    large = controls["uniform500"]
    if large["instance_seed0"] != grid["instance_seed0"]:
        raise ValueError("different grid layouts")
    a = np.asarray(large["aero"]["by_seed_and_instance"]["refined_J"])
    b = matrix(grid["by_seed_and_instance"], lambda r: r["refined_J"])
    add("AeroGraph vs. KM grid, 500 uniform", "count_grid", "uniform500_aero", a - b, b)

    delay = raw("stop_time")
    for seed, group in enumerate(delay["by_seed_and_instance"]):
        for i, row in enumerate(group):
            if (row["seed"], row["instance"]) != (seed, delay["first_instance"] + i):
                raise ValueError("unpaired setup times")
    stages = ("initial", "final")
    for seconds in delay["setup_seconds"]:
        t = str(seconds)

        def gap(row, stage, key=t):
            return row["aero"][key][stage + "_J"] - row["grid"][key][stage + "_J"]

        before, after = (
            matrix(delay["by_seed_and_instance"], lambda r, k=k: gap(r, k)) for k in stages
        )
        family, key = ("stop_time", t + "s_change") if seconds else ("insertion", "change")
        add(f"AeroGraph, {t} s", family, key, after - before, before, closure=True)

    refits = raw("refits")["by_case_method_seed_layout"]["insertion"]
    for method in METHODS:
        pairs = []
        for s, group in enumerate(refits[method]):
            aligned = list(zip(group, delay["by_seed_and_instance"][s], strict=True))
            if any(
                (r["seed"], scene["seed"]) != (s, s) or r["layout_seed"] != scene["instance"]
                for r, scene in aligned
            ):
                raise ValueError("unpaired refit and grid observations")
            pairs.append(aligned)

        def refit_gap(pair, stage):
            row, scene = pair
            policy = row["insertion"][stage]["weighted_energy_J"]
            return policy - scene["grid"]["0"][stage + "_J"]

        before, after = (matrix(pairs, lambda r, k=k: refit_gap(r, k)) for k in stages)
        add(
            f"Refitted {method}, 0 s",
            "refit500",
            method + "_vs_grid_change",
            after - before,
            before,
            closure=True,
        )
    return {
        "draws": DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "seeds": SEEDS,
        "layouts_per_case": 50,
        "estimates": rows,
    }


def results_text(data):
    def fmt(x):
        return "undefined" if x is None else f"{x:.2f}"

    def interval(x):
        return "undefined" if x is None else f"[{x[0]:.2f}, {x[1]:.2f}]"

    lines = [
        "## Results",
        "",
        "All effects and interval endpoints below are percentages. The denominator columns give "
        "the observed mean and smallest resampled mean in kJ-eq. The last column reports the "
        "within-family adjusted probability for the original **additive** contrast. "
        "The [JSON record](../results/wasa_relative_effects.json) retains both terms by layout, "
        "the five omission results and the numbers of nonpositive denominators.",
        "",
    ]
    for kind, heading in (
        ("cost_change", "Cost relative to the reference"),
        ("gap_closed", "Gap closed after insertion on the 500-sensor cohort"),
    ):
        lines.extend(
            [
                "### " + heading,
                "",
                "| Comparison | Effect | 95% interval | Omit one seed | Mean denominator | Draw minimum | Invalid draws | Additive Holm p |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, row in data["estimates"].items():
            if row["kind"] != kind:
                continue
            lines.append(
                f"| {label} | {fmt(row['effect_pct'])} | {interval(row['ci95_pct'])} | "
                f"{interval(row['omit_seed_range_pct'])} | {row['mean_denominator_J'] / 1000:.3f} | "
                f"{row['smallest_draw_denominator_J'] / 1000:.3f} | "
                f"{row['nonpositive_denominator_draws']} | {row['additive_p_holm']:.3g} |"
            )
        lines.append("")
    return "\n".join(lines)


def verify_or_write(stats, split, write=False):
    data = calculate(stats, split)
    before, _, _ = REPORT.read_text().partition("\n## Results\n")
    for path, expected in (
        (
            RESULTS / "wasa_relative_effects.json",
            json.dumps(data, indent=2, allow_nan=False) + "\n",
        ),
        (REPORT, before.rstrip() + "\n\n" + results_text(data)),
    ):
        if write:
            path.write_text(expected)
        elif expected != path.read_text():
            raise ValueError(f"stale relative effect report in {path.name}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    report = verify_or_write(
        load("statistics"), load("split_sensitivity"), parser.parse_args().write
    )
    print(f"Checked {len(report['estimates'])} paired percentage estimates.")
