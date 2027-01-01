"""Publication series, in plotting units, with checks against paired statistics.

The figure code consumes this representation verbatim. Keeping unrounded
values lets an independent reader inspect a particular point or interval
without interpreting coordinates in a PDF or running a solver.
"""

from __future__ import annotations

import math

import numpy as np

from paired_stats import mean_ci

A, G, S = "AeroGraph", "GAT-DRL", "Seq2Seq-RL"
J = "weighted_energy_J"
STAGES = ("plus_2opt", "plus_prune", "plus_merge", "plus_swap", "s16_jpr")


def check_pair(observed, test):
    if not math.isclose(observed, test["mean"], rel_tol=1e-10, abs_tol=1e-8):
        raise ValueError("plotted contrast disagrees with paired analysis")


def scaling(stats):
    tests = stats["tests"]
    panel = {}
    for n, row in stats["scaling"]["uniform"].items():
        case = "uniform" + n
        grid = stats["search_controls"][case]["varied_count"]
        point = {"grid_cpu_s": grid["cpu_ms"] / 1000}
        for model in (A, G, S):
            data = row["neural"][model]["K16"]["full"]
            test = (
                tests["count_grid"][case + "_aero"]
                if model == A
                else tests["grid_neural"][case + "_" + model]
            )
            check_pair(data[J] - grid["refined_J"], test)
            check_pair(data["cpu_ms"] - grid["cpu_ms"], tests["grid_cpu"][case + "_" + model])
            point[model] = {
                "gap_kJ_eq": test["mean"] / 1000,
                "ci95_kJ_eq": [x / 1000 for x in test["ci95"]],
                "cpu_s": data["cpu_ms"] / 1000,
            }
        panel[n] = point
    return panel


def lifetime(stats, matched):
    series = {}
    for layout, stages in stats["operators"].items():
        initial = prev = stages["raw_k1"][J]
        savings = {}
        for stage in STAGES:
            current = stages[stage][J]
            check_pair(current - prev, stats["tests"]["operators"][layout + "_" + stage])
            savings[stage] = 100 * (1 - current / initial)
            prev = current
        series[layout] = savings
    alive = {}
    for method in ("aero", "km", "aero_raw_score"):
        row = matched["summary"][method]
        curve = row["alive_curve"]
        if len(curve) != 40 or curve[19] != row["alive_r20"] or curve[29] != row["alive_r30"]:
            raise ValueError("round mismatch in figure 3")
        alive[method] = curve
    return {"savings_pct": series, "survival_pct": alive}


def ablation(stats, population):
    costs = {}
    for size, panel in stats["pooling"].items():
        for test, code in (("local", "SMM"), ("uav", "MSM"), ("pointer", "MMS"), ("all", "SSS")):
            check_pair(panel[code][J] - panel["MMM"][J], stats["tests"]["factorial"][size][test])
        costs[size] = {label: record[J] / 1000 for label, record in panel.items()}
    targets = {}
    for position, rows in population["summary"].items():
        targets[position] = {}
        for size, obs in rows.items():
            values = obs["rmse_by_seed"]
            if len(values) != 5 or not math.isclose(
                np.sqrt(np.mean(np.square(values))), obs["rmse"], rel_tol=1e-12
            ):
                raise ValueError("incorrect pooled first-message RMSE")
            targets[position][size] = {
                "rmse": obs["rmse"],
                "min": min(values),
                "max": max(values),
            }
    return {"greedy_kJ_eq": costs, "first_message": targets}


def urban_fleet(stats, urban, grid):
    raw = urban["by_seed_and_instance"]
    tests = stats["tests"]
    urban_panel = {}
    for name, reference, test in (
        ("fixed", raw["km16_joint_J"], tests["urban"]["km16_joint_J"]),
        ("grid", grid["by_seed_and_instance"]["urban"]["grid_full_J"], tests["grid_transfer"]["urban"]),
    ):
        # Here positive means a saving. Reverse both signs and interval endpoints.
        cells = np.subtract(reference, raw["aero_joint_J"])
        if cells.shape != (5, 50):
            raise ValueError("unexpected urban comparison shape")
        per_layout = cells.mean(axis=0) / 1000
        check_pair(-per_layout.mean() * 1000, test)
        ci = mean_ci(per_layout)
        np.testing.assert_allclose(ci, -np.array(test["ci95"])[::-1] / 1000, atol=1e-12)
        urban_panel[name] = {
            "by_layout": per_layout.tolist(),
            "mean": float(per_layout.mean()),
            "ci95": ci,
        }
    fleet = {}
    for n in ("200", "300"):
        for count in (2, 3, 4):
            key = f"{n}_{count}"
            b = stats["fleet"][n][f"M{count}"]
            ref = b["baselines"]["K-means-S8+JPR"]
            trial = b["neural"][A]["s8_jpr"]
            fleet[key] = {}
            for field, label in ((J, "cost"), ("makespan_s", "makespan")):
                check_pair(trial[field] - ref[field], tests["fleet_matched"][key + "_" + field])
                fleet[key][label] = 100 * (1 - trial[field] / ref[field])
    return {"urban_saving_kJ_eq": urban_panel, "fleet_saving_pct": fleet}


def publication_series(stats, matched, population, urban, grid):
    return {
        "fig1": "Algorithm schematic. No observations.",
        "fig2": scaling(stats),
        "fig3": lifetime(stats, matched),
        "fig4": ablation(stats, population),
        "fig5": urban_fleet(stats, urban, grid),
    }
