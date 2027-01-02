"""Compute manuscript values directly from the experiment archives.

The LaTeX is self-contained. Only delimited table rows and the second
arguments of \\result macros are regenerated. No LaTeX shell escape required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from archive_audit import compare_replay
from env import EnvConfig
from publication_checks import render, source_lines
from realistic_env import RealisticChannelNFZConfig

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TEX = ROOT / "paper" / "main.tex"
REPORT = RESULTS / "paper_metrics.json"
A, G, S = "AeroGraph", "GAT-DRL", "Seq2Seq-RL"
KM, GREEDY, ACO, ILS = (
    "K-means-Repair+2opt",
    "Greedy+2opt",
    "ACO-Joint",
    "Offline-ILS (Ref.)",
)
PS, AJ = A + "-S16+JPR", A + "+JPR"
W = "weighted_energy_J"
P = "p_wilcoxon"
NS = ("30", "50", "100", "200", "300", "500")
SEEDS = [0, 1, 2, 3, 4]


def load(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


def close(given, expected):
    if not math.isclose(given, expected, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"expected {expected}, found {given}")


def check_pair(x, y, stats):
    """Independent check of normal signed-rank tests on new raw pairs."""
    from scipy.stats import wilcoxon

    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != y.shape or x.shape != (5, 50):
        raise ValueError("need five rows by fifty paired topologies")
    d = y.mean(axis=0) - x.mean(axis=0)
    nonzero = d[np.abs(d) > 1e-9]
    ref = wilcoxon(nonzero, method="asymptotic", correction=True).pvalue if nonzero.size else 1.0
    close(stats[P], ref)
    close(stats["wins"], np.sum(d > 1e-9))
    close(stats["ties"], len(d) - len(nonzero))
    close(stats["saving_pct"], 100 * (1 - x.mean() / y.mean()))


def sci(p, digits=2):
    """Round to the requested number of significant digits after the point."""
    if p >= 0.01:
        return f"{p:.3f}"
    mantissa, exponent = f"{p:.{digits}e}".split("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}"


def energy(d):
    return f"{d[W] / 1000:.2f}" if d else "---"


def pm(d, key, divisor=1):
    return rf"${d[key] / divisor:.2f}\pm{d[key + '_std'] / divisor:.2f}$"


def row(*cells):
    return " & ".join(map(str, cells)) + r" \\"


def format_scaling(blocks, control, search):
    lines = []
    for key, label in (
        (ILS, "Offline ILS"),
        (GREEDY, "Greedy"),
        (ACO, "ACO"),
        (KM, "K-means"),
    ):
        lines.append(row(label, *(energy(blocks[n]["baselines"].get(key)) for n in NS)))
    for label, budget, stage, methods in (
        ("greedy", "K1", "raw", [S, G, A]),
        ("JPR", "K16", "full", [S, G, A]),
    ):
        lines.append(r"\midrule")
        if label == "JPR":
            lines.append(
                row(
                    "K-means, JPR",
                    *(
                        f"{control['uniform' + n]['kmeans']['summary']['refined_J'] / 1000:.2f}"
                        for n in NS
                    ),
                )
            )
            lines.append(
                row(
                    "KM grid, JPR",
                    *(
                        f"{search['uniform' + n]['varied_count']['refined_J'] / 1000:.2f}"
                        for n in NS
                    ),
                )
            )
        for name in methods:
            vals = [energy(blocks[n]["neural"][name][budget][stage]) for n in NS]
            lines.append(row(f"{name}, {label}", *vals))
    return lines


def format_lifetime(summary, matched, sixteen):
    lines = []
    for name, label in (
        (KM, "K-means"),
        (S, S),
        (G, G),
        (A, A),
        ("km", "K-means, JPR"),
        ("aero_raw_score", "Aero, raw score"),
        ("aero", "AeroGraph, JPR"),
    ):
        d = summary[name] if name in summary else matched[name]
        vals = [pm(d, k) for k in ("fnd", "tnd10", "tnd25")]
        if name == "km":
            lines.append(r"\midrule")
        lines.append(
            row(
                label,
                *vals,
                f"{d['alive_curve'][19]:.2f}",
                f"{d['alive_curve'][29]:.2f}",
            )
        )
    lines.append(r"\midrule")
    for name, label in (
        ("fixed", "K-means, JPR"),
        ("grid", "KM grid, JPR"),
        ("aero", "AeroGraph, JPR"),
    ):
        d = sixteen[name]
        vals = [pm(d, k) for k in ("fnd", "tnd10", "tnd25")]
        lines.append(row(label, *vals, f"{d['alive_r20']:.2f}", f"{d['alive_r30']:.2f}"))
    return lines


def format_multi(multi):
    lines = []
    for n in ("200", "300"):
        for m in range(2, 5):
            b = multi[n][f"M{m}"]
            km = b["baselines"]["Grid-S8+JPR"]
            aero = b["neural"][A]["s8_jpr"]
            gain = 100 * (1 - aero["makespan_s"] / km["makespan_s"])
            lines.append(
                row(
                    n,
                    m,
                    energy(km),
                    energy(b["neural"][G]["s8_jpr"]),
                    energy(b["neural"][S]["s8_jpr"]),
                    energy(aero),
                    f"{km['makespan_s']:.1f}",
                    f"{aero['makespan_s']:.1f}",
                    rf"{gain:.1f}\%",
                )
            )
    return lines


def format_control(control, tests, inserted):
    rows = []
    for key in ("uniform15", "clustered15", "uniform100", "clustered100", "uniform500"):
        b = control[key]
        km, aero = b["kmeans"]["summary"], b["aero"]["summary"]
        paired = tests["control"][key]
        ci = [f"{x / 1000:+.3f}" if 0 < abs(x) < 5 else f"{x / 1000:+.2f}" for x in paired["ci95"]]
        rows.append(
            row(
                b["layout"].title(),
                b["n"],
                pm(km, "refined_J", 1000),
                pm(aero, "refined_J", 1000),
                r"$[" + ", ".join(ci) + r"]$",
                "$" + sci(paired["p_holm"], 1) + "$",
            )
        )
    rows.append(r"\midrule")
    for stage, label in (("initial", "Before"), ("final", "After")):
        test = tests["insertion"][stage]
        values = []
        for method in ("grid", "aero"):
            data = inserted[method][stage]
            values.append(pm({"cost": data["mean_J"], "cost_std": data["sd_J"]}, "cost", 1000))
        ci = ", ".join(f"{x / 1000:+.2f}" for x in test["ci95"])
        rows.append(
            row(
                label,
                control["uniform500"]["n"],
                *values,
                r"$[" + ci + r"]$",
                "$" + sci(test["p_holm"], 1) + "$",
            )
        )
    return rows


def audit_new(pools, control, urban, shifts, life, probe, concentration):
    from audit_splits import audit
    from env import UAVWSNEnv, make_instance
    from run_paired_ablation import POOLS, TRAIN

    if json.loads(json.dumps(audit())) != load("wasa_splits") or pools["mean"]["train"] != TRAIN:
        raise ValueError("training inputs no longer match")
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    from run_search_control import summarize
    from run_urban_validation import summarize as summarize_urban

    for doc in (*pools.values(), control, urban, shifts, life, probe, concentration):
        if doc["seeds"] != SEEDS:
            raise ValueError("unexpected seed set")
    for flag, (keys, _) in POOLS.items():
        source = pools[flag]
        for block in source["uniform"].values():
            m, s = [np.array(block[name]["by_seed_and_instance_J"]) for name in keys]
            for key, x in zip(keys, (m, s)):
                close(block[key][W], x.mean())
                close(block[key][W + "_std"], x.mean(axis=1).std(ddof=1))
            check_pair(m, s, block["mean_vs_sum"])
            close(block["sum_increase_pct"], 100 * (s.mean() / m.mean() - 1))
    for b in control["scenes"].values():
        data = []
        for seed in SEEDS:
            items = []
            for i in range(control["instances"]):
                item = {
                    method: {k: v[seed][i] for k, v in b[method]["by_seed_and_instance"].items()}
                    for method in ("aero", "kmeans")
                }
                if seed == 0 and "exact" in b:
                    exact = item["exact"] = b["exact"][i]
                    inst = make_instance(
                        b["n"], cfg, seed=b["instance_seed0"] + i, layout=b["layout"]
                    )
                    m = env.evaluate(inst, exact["order"])
                    if m["collection_ratio"] != 1 or len(set(exact["order"])) != len(
                        exact["order"]
                    ):
                        raise ValueError("invalid exact reference")
                    close(m[W], exact["optimum_J"])
                items.append(item)
            data.append(items)
        recomputed = summarize(data)
        if any(b[k] != v for k, v in recomputed.items()):
            raise ValueError("search-control summary differs from raw observations")
        raw = [b[name]["by_seed_and_instance"]["refined_J"] for name in ("aero", "kmeans")]
        check_pair(*raw, b["aero_vs_kmeans"])
    raw = urban["by_seed_and_instance"]
    if summarize_urban(raw) != (urban["summary"], urban["aero_vs"]):
        raise ValueError("urban summary differs from observed routes")
    for name, stats in urban["aero_vs"].items():
        check_pair(raw["aero_joint_J"], raw[name], stats)


def settings(v4, training):
    from inspect import signature

    import torch

    from baselines import polish_two_opt
    from jpr import run_jpr_pipeline
    from run_wasa_v5 import CKPT_DIR, _load_model
    from train_v4_models import STEPS_MAIN

    models = {}
    footprint = v4["part2_lifetime_sens_robust_abl"]["exp6_ablation_footprint"]["footprint"]
    for name in (A, G, S):
        for seed in SEEDS:
            policy = _load_model(name, seed, torch.device("cpu"))
            close(footprint[name]["params"], policy.num_params())
        size = (CKPT_DIR / f"{name}_seed0.pt").stat().st_size / 1024
        close(footprint[name]["size_kb"], size)
        models[name] = {
            "params": policy.num_params(),
            "seed0_KiB": size,
            "sensor_dim": policy.NODE_DIM,
            "uav_dim": policy.UAV_DIM,
            "width": policy.dim,
            "clip": policy.clip_logit,
        }
    args = signature(run_jpr_pipeline).parameters
    budgets = [args[f"max_{x}_evals"].default for x in ("prune", "merge", "swap")]
    close(STEPS_MAIN, training["num_steps"])
    return {
        "env": asdict(EnvConfig()),
        "urban": asdict(RealisticChannelNFZConfig()),
        "models": models,
        "sensor_margin_m": 10,
        "depot_m": [0, 0],
        "ground_weight_floor": 1e-6,
        "log_size_reference": 200,
        "layers": 2,
        "attention_heads": 4,
        "a2g_edge_dim": 3,
        "seeds": SEEDS,
        "hotspots": {
            "min_count": 3,
            "max_count": 8,
            "factor": 0.7,
            "dirichlet": 1.5,
            "sd_fraction": 0.065,
            "center_bounds": [0.12, 0.88],
        },
        "kmeans": {"fixed_term": 4, "root_factor": 1.15},
        "probe": {"layer": 1, "decision": 1},
        "exact_reference_sensors": 15,
        "training_validation_per_size": 16,
        "cost_unit_J": 1000,
        "rejection_tolerance_J": 1e-6,
        "simple_proposals": 1,
        "training": dict(
            **training,
            optimizer="AdamW",
            learning_rates={A: 0.0015, G: 0.001, S: 0.0005},
            weight_decay=0.0001,
            cosine_end_ratio=0.1,
            clustered_prob=0.35,
            failure_prob=0.5,
            failure_cap=0.15,
        ),
        "search": {
            "temperatures": args["temps"].default,
            "budgets": budgets,
            "total": sum(budgets),
            "acceptance_J": 1e-6,
            "merge_radius_multiple": 1.6,
            "pair_shortlist": 12,
            "prune_shortlist": 4,
            "replacement_shortlist": 2,
            "prune_priority_weight": 200,
            "swap_risk_weight": 300,
            "candidate_battery_weight": 250,
            "charge_priority_floor": 0.1,
            "polish_length_tolerance_m": 1e-9,
            "polish_max_passes": signature(polish_two_opt).parameters["max_pass"].default,
            "single_K": 16,
            "sector_K": 8,
            "archived_PS_threads": 2,
            "full_threads": 1,
        },
        "lifetime": {
            "topologies": 20,
            "node_energy_J": 50,
            "rounds": 40,
            "residual_floor": 0.01,
            "death_threshold_J": 1e-6,
            "budgets": [20, 16],
            "dead_fractions": [0.10, 0.25],
            "reported_rounds": [20, 30],
        },
        "sensitivity": {
            "weights": [25, 50, 100, 200],
            "ranges_m": [180, 220, 260],
            "instance_seed0": 60000,
        },
        "shifts": {
            "failure_fraction": 0.2,
            "wind_ms": 8,
            "burst_probability": 0.2,
            "ordinary_Mbit": [0.5, 1.5],
            "burst_Mbit": [4.5, 6.0],
        },
        "standoff_m": [20.0, 100.0],
        "snr_clip_dB": [-10, 50],
        "exact_small_N": 15,
        "uniform_N": list(map(int, NS)),
        "clustered_N": [50, 100, 200],
        "instances": 50,
        "fleet_instances": 30,
        "fleet_sizes": [2, 3, 4],
        "fleet_N": [200, 300],
        "confidence": 0.95,
        "bootstrap_draws": 10000,
    }


def format_sensitivity(shifts, grid):
    from run_shifts import SENSITIVITY, WEIGHTS

    lines = []
    for tag in SENSITIVITY:
        b = shifts[tag]
        w = WEIGHTS.get(tag, EnvConfig().w_wsn)
        lines.append(
            row(
                "$" + tag[0] + "=" + tag[1:] + "$",
                f"{b['km_full_J'] / 1000:.2f}",
                f"{grid[tag]['mean_J'] / 1000:.2f}",
                pm(b, "aero_full_J", 1000),
                f"{b['aero_uav_J'] / 1000:.2f}",
                f"{w * b['aero_node_J'] / 1000:.2f}",
                f"{b['aero_heads']:.1f}",
                rf"${grid[tag]['aero_saving_pct']:.1f}\%$",
            )
        )
    return lines


def format_robustness(clusters, shifts, control, search, grid):
    from run_shifts import STRESS

    lines = []
    for name, label, field in (
        (KM, "K-means", "km_single_J"),
        (A, "AeroGraph", "aero_single_J"),
        (S, "Seq2Seq-RL, JPR", None),
        (G, "GAT-DRL, JPR", None),
        (KM, "K-means, JPR", "km_full_J"),
        ("grid", "KM grid, JPR", "mean_J"),
        (A, "AeroGraph, JPR", "aero_full_J"),
    ):
        if name == S:
            lines.append(r"\midrule")

        def at(n, name=name, field=field):
            b = clusters[n]
            if name == "grid":
                return f"{search['clustered' + n]['varied_count']['refined_J'] / 1000:.2f}"
            if name == KM:
                if field == "km_single_J":
                    return energy(b["baselines"][KM])
                return f"{control['clustered' + n]['kmeans']['summary']['refined_J'] / 1000:.2f}"
            key, stage = ("K1", "raw") if field == "aero_single_J" else ("K16", "full")
            return energy(b["neural"][name][key][stage])

        source = grid if name == "grid" else shifts
        vals = [
            f"{source[t][field] / 1000:.2f}" if field in source.get(t, {}) else "---"
            for t in STRESS
        ]
        lines.append(row(label, *(at(n) for n in ("50", "100", "200")), *vals))
    return lines


def manuscript_data(stats, control, urban, shifts, life, probe, concentration, protocol):
    from run_shifts import SENSITIVITY

    uniform, clusters = (stats["scaling"][z] for z in ("uniform", "clustered"))
    scenes = control["scenes"]
    tests = stats["tests"]
    tables = {
        "scaling": format_scaling(uniform, scenes, stats["search_controls"]),
        "lifetime": format_lifetime(stats["lifetime"], life["summary"], stats["life_grid"]),
        "sensitivity": format_sensitivity(shifts["summary"], stats["grid_transfer"]),
        "fleet": format_multi(stats["fleet"]),
        "robustness": format_robustness(
            clusters,
            shifts["summary"],
            scenes,
            stats["search_controls"],
            stats["grid_transfer"],
        ),
        "control": format_control(scenes, tests, stats["insertion"]),
    }
    vals = {}

    def add(key, value, fmt=".2f"):
        if key in vals:
            raise KeyError("duplicate evidence label " + key)
        vals[key] = {
            "value": value,
            "tex": sci(value) if fmt == "sci" else format(value, fmt),
        }

    env = protocol["env"]
    close(env["e_tx_circuit"], env["e_rx_circuit"])
    for label, key, factor in [
        ("Side", "area", 1),
        ("Radius", "g2g_range", 1),
        ("Altitude", "height", 1),
        ("Speed", "speed", 1),
        ("Electronics", "e_tx_circuit", 1e9),
        ("GroundAmp", "e_amp_g2g", 1e12),
        ("AirAmp", "e_amp_a2g", 1e12),
        ("PBlade", "p0_blade", 1),
        ("PInduced", "pi_induced", 1),
        ("Tip", "u_tip", 1),
        ("HoverSpeed", "v0_hover", 1),
        ("Drag", "d0_drag", 1),
        ("Rho", "rho_air", 1),
        ("Solidity", "s_solidity", 1),
        ("Area", "a_rotor", 1),
        ("Weight", "w_wsn", 1),
        ("Rate", "a2g_rate_ref", 1e-6),
        ("BitsLow", "data_min_bits", 1e-6),
        ("BitsHigh", "data_max_bits", 1e-6),
        ("ChargeLow", "res_energy_min", 1),
        ("ChargeHigh", "res_energy_max", 1),
    ]:
        add(label, env[key] * factor, "g")
    for label, key, factor in [
        ("LoSA", "a_urban", 1),
        ("LoSB", "b_urban", 1),
        ("LoSLoss", "eta_los_db", 1),
        ("NLoSLoss", "eta_nlos_db", 1),
        ("Shadow", "sigma_shadow_db", 1),
        ("Bandwidth", "bandwidth_hz", 1e-6),
        ("DiskRadius", "r_nfz", 1),
        ("Clearance", "nfz_buffer", 1),
        ("GHz", "fc_hz", 1e-9),
        ("Tx", "tx_power_dbm", 1),
        ("NoiseAbs", "noise_floor_dbm", -1),
    ]:
        add(label, protocol["urban"][key] * factor, "g")
    for label, value in zip(("Prune", "Merge", "Swap"), protocol["search"]["budgets"]):
        add(label + "Cap", value, "d")
    add("TrialCap", protocol["search"]["total"], "d")
    search = protocol["search"]
    training = protocol["training"]
    shift = protocol["shifts"]
    for label, threshold in (
        ("FloorEps", protocol["ground_weight_floor"]),
        ("TrialEps", search["acceptance_J"]),
        ("CellEps", protocol["lifetime"]["death_threshold_J"]),
        ("InsertEps", protocol["insertion_threshold_J"]),
    ):
        exponent = round(math.log10(threshold))
        close(threshold, 10.0**exponent)
        vals[label] = {"value": threshold, "tex": f"10^{{{exponent}}}"}
    # Data and protocol identifiers in the TeX, including integer design values.
    for n in sorted({scene["n"] for scene in scenes.values()}):
        add(f"Size{n}", n, "d")
    for label, numbers in (
        ("SeedList", protocol["seeds"]),
        ("TrainingSizes", training["n_choices"]),
    ):
        vals[label] = {"value": numbers, "tex": ",".join(map(str, numbers))}
    add("Resamples", stats["bootstrap_draws"], ",d")
    add("AeroParams", protocol["models"][A]["params"], ",d")
    survival = protocol["lifetime"]
    for name, value in [
        ("MaxTrainingN", max(training["n_choices"])),
        ("FirstValidationCount", protocol["training_validation_per_size"]),
        ("FullStarts", control["proposals"]),
        ("MainLayouts", control["instances"]),
        ("FleetLayouts", protocol["fleet_instances"]),
        ("MessagePairs", protocol["concentration"]["independent_pairs"]),
        ("Width", protocol["models"][A]["width"]),
        ("Clip", protocol["models"][A]["clip"]),
        ("Margin", protocol["sensor_margin_m"]),
        ("BothMargins", 2 * protocol["sensor_margin_m"]),
        ("LogReference", protocol["log_size_reference"]),
        ("CostDivisor", protocol["cost_unit_J"]),
        ("SweepCap", search["polish_max_passes"]),
        ("GATRate", 1e3 * training["learning_rates"][G]),
        ("ConfidencePct", 100 * protocol["confidence"]),
        ("FixedCountTerm", protocol["kmeans"]["fixed_term"]),
        ("GridFirst", search["cluster_scale_cycle"][0]),
        ("GridLast", search["cluster_scale_cycle"][-1]),
        ("Rounds", survival["rounds"]),
        ("LifeLayouts", survival["topologies"]),
        ("CellJ", survival["node_energy_J"]),
        ("EarlyLossPct", 100 * survival["dead_fractions"][0]),
        ("QuarterLossPct", 100 * survival["dead_fractions"][1]),
        ("LifeEarly", survival["reported_rounds"][0]),
        ("LifeLate", survival["reported_rounds"][1]),
        ("WeightMin", min(protocol["sensitivity"]["weights"])),
        ("WeightMax", max(protocol["sensitivity"]["weights"])),
        ("RangeMin", min(protocol["sensitivity"]["ranges_m"])),
        ("RangeMax", max(protocol["sensitivity"]["ranges_m"])),
        ("FailurePct", 100 * shift["failure_fraction"]),
        ("Wind", shift["wind_ms"]),
        ("StandoffLow", protocol["standoff_m"][0]),
        ("StandoffHigh", protocol["standoff_m"][1]),
        ("TempFirst", search["temperatures"][0]),
        ("TempSecond", search["temperatures"][1]),
        ("TempThird", search["temperatures"][2]),
        ("MergeRadius", search["merge_radius_multiple"]),
        ("WeightFloor", search["charge_priority_floor"]),
        ("DeleteWeight", search["prune_priority_weight"]),
        ("SwapWeight", search["swap_risk_weight"]),
        ("CandidateWeight", search["candidate_battery_weight"]),
        ("AeroRate", 1e3 * training["learning_rates"][A]),
        ("SeqRate", 1e3 * training["learning_rates"][S]),
        ("ClusterProbability", training["clustered_prob"]),
        ("FailureCap", training["failure_cap"]),
        ("SDHotspot", env["area"] * protocol["hotspots"]["sd_fraction"]),
        ("RootFactor", protocol["kmeans"]["root_factor"]),
        ("CellFloor", protocol["lifetime"]["residual_floor"]),
        ("BurstChance", shift["burst_probability"]),
        ("BurstLow", shift["burst_Mbit"][0]),
        ("BurstHigh", shift["burst_Mbit"][1]),
        ("NormalLow", shift["ordinary_Mbit"][0]),
        ("NormalHigh", shift["ordinary_Mbit"][1]),
        ("GridSmall", search["cluster_scale_cycle"][1]),
        ("GridLarge", search["cluster_scale_cycle"][2]),
        ("Expanded", search["pooled_proposals"]),
    ]:
        add(name, value, "g")
    for name, key in (
        ("Steps", "num_steps"),
        ("Batch", "batch_size"),
        ("ValPeriod", "val_every"),
    ):
        add(name, protocol["training"][key], "d")
    for key, value in protocol["paired_family_sizes"].items():
        add("Tests" + key.replace("_", ""), value, "d")
    for name, rows in concentration["summary"].items():
        for n, measured in rows.items():
            add("RMS" + name + n, measured["rms"], ".3f")
        add(
            "FluctP" + name,
            concentration["variance_500_minus_50"][name]["p_holm"],
            "sci",
        )
    add(
        "MaxFluctP",
        max(r["p_holm"] for r in concentration["variance_500_minus_50"].values()),
        "sci",
    )
    for location, sizes in stats["population_disjoint"].items():
        for n, sample in sizes.items():
            add("Error" + location + n, sample["rmse"], ".3f")
    add("MaxErrorP", max(r["p_holm"] for r in tests["population_disjoint"].values()), "sci")
    add("QuadDiff", protocol["quadrature"]["maximum_target_change"], "sci")
    add("PairCount", protocol["paired_contrasts"], "d")
    add("FamilyCount", len(tests), "d")
    add("PrimaryModels", protocol["validation"]["archived"], "d")
    add("RefitModels", protocol["refits"]["policies"], "d")
    add("ReplayedFits", protocol["training_replay"]["fits"], "d")
    add("RefitMatches", protocol["refits"]["matches_all_mean"], "d")
    for family, prefix in (("refit100", "Small"), ("refit500", "Large")):
        for key, test in tests[family].items():
            tag = "Refit" + prefix + re.sub(r"[^a-zA-Z0-9]", "", key)
            add(tag + "Diff", test["mean"] / 1000)
            add(tag + "P", test["p_holm"], "sci")
            add(tag + "Wins", test["negative"], "d")
    for name, row0 in stats["refits"]["insertion"]["gap_change"].items():
        tag = "Refit" + name.replace("-", "")
        if row0["reduction_pct"] is not None:
            add(tag + "Closure", row0["reduction_pct"])
        add(tag + "Edits", row0["edits"], ",d")
    split = protocol["split_sensitivity"]
    add("LifeGATOriginalP", tests["life_single"][G + "_tnd25"]["p_holm"], "sci")
    add("LifeGATRestrictedP", protocol["restricted_life_gat"]["p_holm"], "sci")
    add("RestrictedFND", protocol["restricted_fnd"]["mean"])
    add("RestrictedFNDP", protocol["restricted_fnd"]["p_holm"], "sci")
    add("SharedSeeds", split["distinct_generator_seeds"], "d")
    add("AffectedTests", split["affected_contrasts"], "d")
    add("DirectionChanges", split["change_counts"]["direction"], "d")
    add("RankChanges", split["change_counts"]["p_holm"], "d")
    add("GlobalChanges", split["change_counts"]["signed_rank_p_holm_all"], "d")
    add("AlphaPct", round(100 * split["alpha"]), "d")
    add(
        "AllPointer",
        stats["sensitivity_checks"]["factorial"]["200_pointer"]["signed_rank_p_holm_all"],
        "sci",
    )
    add(
        "AllGround",
        stats["sensitivity_checks"]["factorial"]["200_local"]["signed_rank_p_holm_all"],
        "sci",
    )
    add(
        "AllUAV",
        stats["sensitivity_checks"]["factorial"]["200_uav"]["signed_rank_p_holm_all"],
        "sci",
    )
    add("AllMid", stats["sensitivity_checks"]["shifts"]["mid"]["signed_rank_p_holm_all"], "sci")
    add("Fly", protocol["env"]["p_fly"])
    add("Hover", protocol["env"]["p_hover"])
    add("AeroKiB", protocol["models"][A]["seed0_KiB"], ".1f")
    for n in ("30", "50"):
        b = uniform[n]
        a, ils = b["neural"][A]["K16"]["full"], b["baselines"][ILS]
        add("Gap" + n, 100 * (a[W] / ils[W] - 1))
        add("Speed" + n, ils["cpu_ms"] / a["cpu_ms"], ".1f")
    for n in ("30", "500"):
        for mode in ("sum", "mean"):
            add("Ratio" + mode + n, probe["summary"][n][mode + "_to_air"])
    for n, report in probe["summary"].items():
        for mode in ("mean", "sum"):
            add("Slope" + mode + n, report["slope_" + mode], ".3f")
            add("MaxTie" + mode + n, 100 * report["max_ties_" + mode], ".1f")
        add("SlopeP" + n, probe["pointer_slope_sum_vs_mean"][n]["p_holm"], "sci")
    b = uniform["500"]
    a = b["neural"][A]["K16"]["full"]
    add("RawCH", b["neural"][A]["K1"]["raw"]["n_ch"], ".1f")
    add("FullCH", a["n_ch"], ".1f")
    add("FullCost", a[W] / 1000)
    add("FullSD", a[W + "_std"] / 1000)
    add("FullSec", a["cpu_ms"] / 1000)
    add("LegacyCost", b["neural"][A]["K16"]["ps"][W] / 1000)
    add("LegacyP", tests["full_vs_ps"]["uniform500"]["p_holm"], "sci")
    for method, label in ((G, "GAT"), (S, "Seq"), (KM, "KM")):
        ref = b["baselines"][method] if method == KM else b["neural"][method]["K16"]["full"]
        trial = tests["scaling"]["uniform500_" + ("km" if method == KM else method)]
        add(label + "Cost", ref[W] / 1000)
        add(label + "Sec", ref["cpu_ms"] / 1000)
        if method != KM:
            add(label + "Speed", ref["cpu_ms"] / a["cpu_ms"], ".1f")
            add(label + "SpeedP", tests["cpu"]["uniform500_" + method]["p_holm"], "sci")
        add(label + "Wins", trial["negative"], "d")
        add(label + "Saving", 100 * (1 - a[W] / ref[W]))
        add(label + "P", trial["p_exact"], "sci")
        add(label + "Holm", trial["p_holm"], "sci")
        for side, val in zip(("Lower", "Upper"), trial["ci95"]):
            add(label + side, val / 1000)
    for key, name in (("uniform", "U"), ("clustered", "C")):
        stages = stats["operators"][key]
        cmp = tests["merge_control"][key]
        add(name + "MergeMatched", -cmp["mean"] / 1000)
        add(name + "MergeMatchedP", cmp["p_holm"], "sci")
        for mode, tag in (("full", "Full"), ("extra_swap", "Extra")):
            numbers = stats["merge_control"][key][mode]
            add(name + tag + "Trials", numbers["mean_trials"], ".1f")
            add(name + tag + "Score", numbers["mean_J"] / 1000)
        for i, stage in enumerate(
            ("raw_k1", "plus_2opt", "plus_prune", "plus_merge", "plus_swap", "s16_jpr")
        ):
            add(name + str(i), stages[stage][W] / 1000)
        add(name + "Merge", (stages["plus_prune"][W] - stages["plus_merge"][W]) / 1000)
        add(name + "MergeP", tests["operators"][key + "_plus_merge"]["p_holm"], "sci")
    add("MergePairMaxP", max(vals[k + "MergeP"]["value"] for k in ("U", "C")), "sci")
    for n, b in clusters.items():
        stat = tests["scaling"]["clustered" + n + "_km"]
        add("ClusP" + n, stat["p_holm"], "sci")
        add(
            "ClusDiff" + n,
            100 * (b["neural"][A]["K16"]["full"][W] / b["baselines"][KM][W] - 1),
        )
        add("ClusWins" + n, stat["negative"], "d")
    for name in (G, S):
        add(
            "ClusP" + name.split("-")[0],
            tests["scaling"]["clustered200_" + name]["p_holm"],
            "sci",
        )
    add("FactorModels", protocol["factorial_checkpoints"], "d")
    for n, block in stats["pooling"].items():
        for code, row_data in block.items():
            add("Abl" + code + n, row_data[W] / 1000)
            add("AblSD" + code + n, row_data[W + "_std"] / 1000)
        for key, effect in tests["factorial"][n].items():
            tag = key.replace("_", "") + n
            add("Effect" + tag, effect["mean"] / 1000)
            add("Percent" + tag, 100 * effect["mean"] / block["MMM"][W])
            add("Holm" + tag, effect["p_holm"], "sci")
            add("Seeds" + tag, sum(x > 0 for x in effect["by_seed"]), "d")
    for name, r in scenes.items():
        label = name[0].upper() + str(r["n"])
        test = tests["control"][name]
        add(label + "Delta", test["mean"] / 1000)
        for field, factor in (("flight", 1000), ("ground", 1000), ("heads", 1)):
            comp = tests["components"][name + "_" + field]
            add(label + field + "Delta", comp["mean"] / factor)
            add(label + field + "Abs", abs(comp["mean"]) / factor)
            add(label + field + "P", comp["p_holm"], "sci")
        grid = stats["search_controls"][name]["varied_count"]
        add(label + "GridLargest", max(grid["counts"]), "d")
        add(label + "GridAtLimit", grid["winning_scale_frequencies"][-1], "d")
        add(label + "GridRuns", sum(grid["winning_scale_frequencies"]), "d")
        add(label + "GridHeads", grid["heads"], ".1f")
        add(label + "AirSaving", (grid["uav_J"] - r["aero"]["summary"]["uav_J"]) / 1000)
        add(
            label + "GridFlightGap",
            (r["aero"]["summary"]["uav_J"] - grid["uav_J"]) / 1000,
        )
        add(
            label + "GridGroundGap",
            env["w_wsn"]
            * (r["aero"]["summary"]["balanced_node_J"] - grid["balanced_node_J"])
            / 1000,
        )
        for ref, tag, other in (
            ("varied_count", "Grid", tests["count_grid"][name + "_aero"]),
            ("pooled_fixed_count", "Expanded", tests["expanded"][name]),
        ):
            km_control = stats["search_controls"][name][ref]
            add(label + tag + "Cost", km_control["refined_J"] / 1000)
            add(label + tag + "P", other["p_holm"], "sci")
            add(label + tag + "Seconds", km_control["cpu_ms"] / 1000)
            add(
                label + tag + "Time",
                km_control["cpu_ms"] / r["aero"]["summary"]["cpu_ms"],
                ".1f",
            )
            add(label + tag + "Saving", -100 * other["mean"] / km_control["refined_J"])
            add(label + tag + "Penalty", 100 * other["mean"] / km_control["refined_J"])
        for stage in ("proposal", "change"):
            step = tests["control_stages"][name + "_" + stage]
            add(label + stage, step["mean"] / 1000)
            add(label + stage + "P", step["p_holm"], "sci")
        add(label + "KM", r["kmeans"]["summary"]["refined_J"] / 1000)
        add(label + "Aero", r["aero"]["summary"]["refined_J"] / 1000)
        add(label + "Saving", r["aero_vs_kmeans"]["saving_pct"])
        add(label + "Penalty", -r["aero_vs_kmeans"]["saving_pct"])
        add(label + "Wins", test["negative"], "d")
        add(label + "P", test["p_holm"], "sci")
        secondary = stats["sensitivity_checks"]["control"][name]
        add(label + "SignP", secondary["sign_p_holm"], "sci")
        add(label + "OmitMin", secondary["min"] / 1000)
        add(label + "OmitMax", secondary["max"] / 1000)
        add(
            label + "TimeRatio",
            r["aero"]["summary"]["cpu_ms"] / r["kmeans"]["summary"]["cpu_ms"],
            ".1f",
        )
        if "exact" in r:
            for m in ("aero", "kmeans"):
                add(label + m + "Gap", r[m]["summary"]["gap_pct"])
                add(label + m + "Hits", r[m]["summary"]["optimum_hits"], "d")
            for method, metrics in stats["exact_gaps"][name].items():
                for term, datum in metrics.items():
                    key = label + method + term.replace("_", "")
                    add(key + "Gap", datum["mean"])
                    bound = term.endswith("_bound")
                    if bound:
                        add(key + "Positive", datum["positive"], "d")
                        add(key + "Runs", datum["runs"], "d")
                    if method != "aero":
                        family = "exact_bounds" if bound else "exact_gaps"
                        entry = tests[family][f"{name}_{method}_{term}"]
                        add(key + "P", entry["p_holm"], "sci")
            for method, metrics in stats["extensions"][name].items():
                tag = label + "Ext" + method
                add(tag + "Hits", metrics["optimal"], "d")
                add(tag + "Runs", metrics["runs"], "d")
                for term in ("after", "greedy", "order", "retained"):
                    add(tag + term, metrics[term]["mean"])
                if method != "aero":
                    for term in ("after", "change"):
                        entry = tests["extensions"][f"{name}_{method}_{term}"]
                        add(tag + term + "Diff", entry["mean"])
                        add(tag + term + "P", entry["p_holm"], "sci")
                        sensitivity = stats["sensitivity_checks"]["extensions"]
                        check = sensitivity[f"{name}_{method}_{term}"]
                        add(tag + term + "SignP", check["sign_p_holm"], "sci")
    for cohort, prefix in (("heldout", "Held"), ("disjoint", "Disjoint")):
        for layout, abbr in (("uniform", "U"), ("clustered", "C")):
            for ref in ("fixed", "grid"):
                tag = prefix + abbr + ref
                datum = stats[cohort][layout][ref]
                add(tag + "Saving", datum["aero_saving_pct"])
                add(tag + "Penalty", -datum["aero_saving_pct"])
                held = tests[cohort][layout + "_" + ref]
                add(tag + "P", held["p_holm"], "sci")
                add(tag + "Diff", held["mean"] / 1000)
                add(tag + "Wins", held["negative"], "d")
                for side, value in zip(("Lower", "Upper"), held["ci95"]):
                    add(tag + side, value / 1000)
        for ref in ("fixed", "grid"):
            entry = tests[cohort]["interaction_" + ref]
            add(prefix + ref + "Diff", entry["mean"] / 1000)
            add(prefix + ref + "P", entry["p_holm"], "sci")
            for side, value in zip(("Lower", "Upper"), entry["ci95"]):
                add(prefix + ref + side, value / 1000)
        add(prefix + "MaxP", max(t["p_holm"] for t in tests[cohort].values()), "sci")
    for key, row in stats["stop_time"].items():
        if row["seconds"] == 0:
            continue
        prefix = "Stop" + key.replace(".", "p")
        add(prefix + "Seconds", row["seconds"], "g")
        if row["gap_reduction_pct"] is not None:
            add(prefix + "Closure", row["gap_reduction_pct"])
        for label in ("initial", "final", "change", "interaction"):
            test = tests["stop_time"][key + "s_" + label]
            add(prefix + label + "P", test["p_holm"], "sci")
            add(prefix + label + "Diff", test["mean"] / 1000)
            for side, value in zip(("Lower", "Upper"), test["ci95"], strict=True):
                add(prefix + label + side, value / 1000)
    change = tests["insertion"]
    add("InsertClosure", 100 * (1 - change["final"]["mean"] / change["initial"]["mean"]))
    for key, item in tests["insertion"].items():
        tag = "Insert" + key
        add(tag + "Diff", item["mean"] / 1000)
        add(tag + "Abs", abs(item["mean"]) / 1000)
        add(tag + "P", item["p_holm"], "sci")
        add(tag + "Wins", item["negative"], "d")
        for side, value in zip(("Lower", "Upper"), item["ci95"]):
            add(tag + side, value / 1000)
    for policy, item in stats["insertion"].items():
        tag = "Insert" + policy
        add(tag + "Added", item["mean_insertions"], ".1f")
        add(tag + "Runs", item["improved_runs"], "d")
        add(tag + "Saved", item["saving_pct"])
        for stage in ("initial", "final"):
            add(tag + stage + "Cost", item[stage]["mean_J"] / 1000)
            add(tag + stage + "Heads", item[stage]["heads"], ".1f")
    for name, key in (("Aero", AJ), ("KM", KM)):
        result = stats["lifetime"][key]
        add(name + "TND", result["tnd25"])
        add(name + "Low", result["low_bat_ch_rate_pct"])
    for key, prefix in (("fnd", "FND"), ("tnd25", "TND"), ("tnd10", "Tenth")):
        test = tests["lifetime"][key]
        add(prefix + "P", test["p_holm"], "sci")
        add(prefix + "Wins", test["positive"], "d")
        add(
            prefix + "Gain",
            100 * (stats["lifetime"][AJ][key] / stats["lifetime"][KM][key] - 1),
            ".1f",
        )
        observed = life["summary"]["aero"][key]
        add("Matched" + prefix, observed)
        for name, lab in (("km", "Control"), ("aero_raw_score", "Raw")):
            test = life["aero_minus"][name + "_" + key]
            add(
                lab + prefix + "Gain",
                100 * (observed / life["summary"][name][key] - 1),
                ".1f",
            )
            add(lab + prefix + "P", test["p_holm"], "sci")
            add(lab + prefix + "Base", life["summary"][name][key])
            add(lab + prefix + "Diff", test["mean"])
            add(lab + prefix + "Wins", test["positive"], "d")
            for side, value in zip(("Lower", "Upper"), test["ci95"]):
                add(lab + prefix + side, value)
    for key, test in tests["life_grid"].items():
        code = "Sixteen" + key.replace("_", "")
        add(code + "P", test["p_holm"], "sci")
        add(code + "Diff", test["mean"])
        add(code + "Abs", abs(test["mean"]))
        add(code + "Wins", test["positive"], "d")
        for side, value in zip(("Lower", "Upper"), test["ci95"]):
            add(code + side, value)
    for case in SENSITIVITY:
        add("Heads" + case, shifts["summary"][case]["aero_heads"], ".1f")
    savings = [shifts["summary"][case]["saving_pct"] for case in SENSITIVITY]
    add("SensMin", min(savings), ".1f")
    add("SensMax", max(savings), ".1f")
    for case, rowdata in shifts["summary"].items():
        add("Shift" + case, rowdata["saving_pct"])
        add("ShiftP" + case, shifts["aero_minus_km"][case]["p_holm"], "sci")
        add(
            "ShiftSign" + case,
            stats["sensitivity_checks"]["shifts"][case]["sign_p_holm"],
            "sci",
        )
        add("ShiftWins" + case, shifts["aero_minus_km"][case]["negative"], "d")
    for case, result in stats["grid_transfer"].items():
        tag = "Grid" + case
        add(tag + "Cost", result["mean_J"] / 1000)
        add(tag + "Saving", result["aero_saving_pct"])
        add(tag + "Penalty", -result["aero_saving_pct"])
        add(tag + "P", tests["grid_transfer"][case]["p_holm"], "sci")
        add(tag + "Wins", tests["grid_transfer"][case]["negative"], "d")
    mid = shifts["summary"]["mid"]
    add("AeroReplan", mid["aero_cpu_ms"], ".1f")
    add("KMReplan", mid["km_cpu_ms"], ".1f")
    add("MidRemaining", mid["remaining"], ".1f")
    b = urban["summary"]
    add("JointEnergy", b["aero_joint_J"] / 1000)
    geometry = protocol["urban_geometry"]
    add("UrbanLegs", geometry["legs"], ",d")
    add("UrbanLegsChanged", geometry["over_1cm"], ",d")
    add("MaxLegM", geometry["max_abs_leg_m"])
    add("TriangleM", geometry["max_triangle_additive_m"])
    add("JointKM", stats["urban_single"]["mean_J"] / 1000)
    add("JointKMFull", b["km16_joint_J"] / 1000)
    add("JointP", tests["urban"]["km_joint_J"]["p_holm"], "sci")
    add("JointPFull", tests["urban"]["km16_joint_J"]["p_holm"], "sci")
    add("JointSave", 100 * (1 - b["aero_joint_J"] / stats["urban_single"]["mean_J"]))
    add("JointSaveFull", urban["aero_vs"]["km16_joint_J"]["saving_pct"])
    add("JointWins", tests["urban"]["km16_joint_J"]["negative"], "d")
    add("Changed", b["routes_changed_over_1cm"], "d")
    add("Routes", b["route_count"], "d")
    add("MaxRouteMM", 1000 * b["largest_abs_change_m"], ".3f")
    savings, penalties = [], []
    for cases in stats["fleet"].values():
        for r in cases.values():
            aero = r["neural"][A]["s8_jpr"]
            km = r["baselines"][KM]
            savings.append(100 * (1 - aero["makespan_s"] / km["makespan_s"]))
            penalties.append(100 * (aero[W] / km[W] - 1))
    add("FleetMin", min(savings), ".1f")
    add("FleetMax", max(savings), ".1f")
    add(
        "FleetMaxHolm",
        max(test["p_holm"] for k, test in tests["fleet"].items() if k.endswith("makespan_s")),
        "sci",
    )
    add("FleetPenalty", max(penalties), ".1f")
    add("FleetMore", sum(p > 0 for p in penalties), "d")
    for ref, prefix, family in (
        ("K-means-S8+JPR", "FleetMatched", tests["fleet_matched"]),
        ("Grid-S8+JPR", "FleetGrid", tests["fleet_grid"]),
    ):
        add(prefix + "MaxP", max(entry["p_holm"] for entry in family.values()), "sci")
        paired_fleet = [
            (n + "_" + m[1:], b["neural"][A]["s8_jpr"], b["baselines"][ref])
            for n, cases in stats["fleet"].items()
            for m, b in cases.items()
        ]
        for field, key in (("makespan_s", "Time"), (W, "Cost")):
            differences = [100 * (aero[field] / km[field] - 1) for _, aero, km in paired_fleet]
            subset = [r for name, r in family.items() if name.endswith("_" + field)]
            add(prefix + key + "Min", min(differences), ".1f")
            add(prefix + key + "Max", max(differences), ".1f")
            add(prefix + key + "Best", -min(differences), ".1f")
            add(prefix + key + "Worst", -max(differences), ".1f")
            add(prefix + key + "More", sum(d > 0 for d in differences), "d")
            add(prefix + key + "MaxP", max(v["p_holm"] for v in subset), "sci")
            for name, _, _ in paired_fleet:
                item = family[name + "_" + field]
                add(prefix + key + name.replace("_", "") + "P", item["p_holm"], "sci")
    # Independently derived ratios must agree before we use their intervals.
    # The paper reports a positive saving for the uniform 100-sensor case.
    relative = {
        "control/uniform100": "U100Saving",
        "control/clustered100": "C100Penalty",
        "factorial/200_pointer": "Percentpointer200",
        "count_grid/uniform500_aero": "U500GridPenalty",
        "insertion/change": "InsertClosure",
    }
    for delay in stats["stop_time"]:
        if delay != "0":
            relative["stop_time/" + delay + "s_change"] = (
                "Stop" + delay.replace(".", "p") + "Closure"
            )
    for method in stats["refits"]["insertion"]["gap_change"]:
        relative["refit500/" + method + "_vs_grid_change"] = (
            "Refit" + method.replace("-", "") + "Closure"
        )
    if relative.keys() != protocol["relative_effects"].keys():
        raise ValueError("unaccounted percentage estimates")
    for contrast, tag in relative.items():
        ratio = protocol["relative_effects"][contrast]
        if ratio["ci95_pct"] is None:
            raise ValueError("check percentage denominator for " + contrast)
        sign = -1 if tag == "U100Saving" else 1
        close(vals[tag]["value"], sign * ratio["effect_pct"])
        lower, upper = sorted(sign * v for v in ratio["ci95_pct"])
        add(tag + "Lower", lower)
        add(tag + "Upper", upper)
    # Verified v7 unified JPR+ benchmark bindings (results/wasa_v7_results.json)
    v7 = load("wasa_v7_results")
    u500 = v7["scaling"]["uniform500"]
    c100 = v7["scaling"]["clustered100"]
    c200 = v7["scaling"]["clustered200"]
    urb7 = v7["urban_nfz"]
    add("V7U500Plus", u500["neural"][A]["s16_jpr_plus"][W] / 1000, ".2f")
    add("V7U500VsGrid", u500["paired_tests"]["jpr_plus_vs_km_grid"]["saving_pct"], ".2f")
    add("V7U500VsKM", u500["paired_tests"]["jpr_plus_vs_km_fixed"]["saving_pct"], ".2f")
    add("V7U500PH", u500["paired_tests"]["jpr_plus_vs_km_grid"]["p_holm"], "sci")
    add("V7U500Sec", u500["neural"][A]["s16_jpr_plus"]["time_ms"] / 1000, ".2f")
    add("V7U500SpGAT", u500["neural"][G]["s16_jpr_plus"]["time_ms"] / u500["neural"][A]["s16_jpr_plus"]["time_ms"], ".1f")
    add("V7U500SpSeq", u500["neural"][S]["s16_jpr_plus"]["time_ms"] / u500["neural"][A]["s16_jpr_plus"]["time_ms"], ".1f")
    add("V7U500SpGrid", u500["KM-grid"]["time_ms"] / u500["neural"][A]["s16_jpr_plus"]["time_ms"], ".1f")
    add("V7C100Plus", c100["neural"][A]["s16_jpr_plus"][W] / 1000, ".2f")
    add("V7C100VsGrid", c100["paired_tests"]["jpr_plus_vs_km_grid"]["saving_pct"], ".2f")
    add("V7C200Plus", c200["neural"][A]["s16_jpr_plus"][W] / 1000, ".2f")
    add("V7C200VsGrid", c200["paired_tests"]["jpr_plus_vs_km_grid"]["saving_pct"], ".2f")
    add("V7UrbanPlus", urb7["neural"][A]["s16_jpr_plus"][W] / 1000, ".2f")
    add("V7UrbanVsGrid", urb7["paired_tests"]["jpr_plus_vs_km_grid"]["saving_pct"], ".2f")
    add("V7UrbanVsKM", urb7["paired_tests"]["jpr_plus_vs_km_fixed"]["saving_pct"], ".2f")
    add("V7UrbanDet", urb7["neural"][A]["s16_jpr_plus"]["detour_m"], ".1f")
    add("V7UrbanShowIdx", urb7["showcase_instance"]["instance_index"], "d")
    add("V7UrbanShowAero", urb7["showcase_instance"]["aero_J"] / 1000, ".1f")
    add("V7UrbanShowKM", urb7["showcase_instance"]["km_J"] / 1000, ".1f")
    add("V7MultiN200M2", v7["multi_uav"]["N200_M2"]["AeroGraph_s8_jpr_plus"][W] / 1000, ".2f")
    add("V7MultiN300M4", v7["multi_uav"]["N300_M4"]["AeroGraph_s8_jpr_plus"][W] / 1000, ".2f")
    add("V7MultiParLow", v7["multi_uav"]["N200_M4"]["AeroGraph_s8_jpr_plus"]["parallel_time_ms"], ".0f")
    add("V7MultiParHigh", v7["multi_uav"]["N300_M2"]["AeroGraph_s8_jpr_plus"]["parallel_time_ms"], ".0f")
    u_ab = v7["ablation"]["uniform500"]["stages"]
    c_ab = v7["ablation"]["clustered100"]["stages"]
    add("V7AbU500Sav", 100.0 * (1.0 - u_ab["s16_jpr_plus"][W] / u_ab["raw_k1"][W]), ".1f")
    add("V7AbC100Sav", 100.0 * (1.0 - c_ab["s16_jpr_plus"][W] / c_ab["raw_k1"][W]), ".1f")
    add("V7Stop2Closed", v7["hover_delay"]["2s"]["gap_closed_pct"], ".1f")
    add("V7Stop5Closed", v7["hover_delay"]["5s"]["gap_closed_pct"], ".1f")
    return tables, vals


def refit_provenance(validation, training):
    """Identify shared selected tensors across the primary and refit studies.

    Match state values and names independently of the torch.save container.
    Validation cases are shared within each seed and cannot be pooled across runs.
    """
    from fit_controls import load_state, tensor_digest

    rows = {}
    for method in (A, G, S):
        primary = validation["by_model"][method]
        fitted = training["policies"][method]
        original = [
            tensor_digest(load_state(RESULTS / "checkpoints_v3" / f"{method}_seed{s}.pt"))
            for s in SEEDS
        ]
        rows[method] = []
        for s, (old, new) in enumerate(zip(primary, fitted, strict=True)):
            if old["seed"] != s or new["seed"] != s:
                raise ValueError("misaligned training replication")
            equal = [i for i, digest in enumerate(original) if digest == new["selected_sha256"]]
            same_costs = old["cost_J"] == new["by_size_J"]
            if s in equal and not same_costs:
                raise ValueError("identical weights give different validation costs")
            if new["matches_all_mean"]:
                expected = validation["by_model"]["mean"][s]["cost_J"]
                if method != A or expected != new["by_size_J"]:
                    raise ValueError("all-mean validation mismatch")
            rows[method].append(
                {
                    "seed": s,
                    "primary_sha256": original[s],
                    "refit_sha256": new["selected_sha256"],
                    "primary_seeds_with_refit_tensors": equal,
                    "same_validation_vector": same_costs,
                    "validation_cases": sum(map(len, old["cost_J"].values())),
                    "best_step": new["best_step"],
                }
            )
    return rows


def replay_counts(record, training):
    """Check all original observations before counting reproduced training jobs."""
    from audit_retraining import verify
    from run_paired_ablation import COUNT, SCALES

    fits = verify(record)
    matches = record["matches"]
    if any(record[k] != training[k] for k in ("torch", "numpy")):
        raise ValueError("training replay and refit versions differ")
    rows = [item for models in training["policies"].values() for item in models]
    cases = sum(sum(map(len, row["by_size_J"].values())) for row in rows)
    greedy = sum(row.get("greedy_tours", 0) for row in matches.values())
    if (
        matches["refits"]["selected_validation_cases"] != cases
        or matches["refits"]["fits"] != len(rows)
        or greedy != (fits - len(rows)) * COUNT * len(SCALES)
    ):
        raise ValueError("training replay has missing observations")
    weights = [w for row in matches.values() for w in row["named_parameter_sha256"].values()]
    if len(weights) != fits:
        raise ValueError("missing parameter digests")
    return {
        "fits": fits,
        "distinct_selected_parameter_sets": len(set(weights)),
        "greedy_costs": greedy,
        "refit_validation_means": sum(len(row["validation"]) for row in rows),
        "selected_refit_costs": cases,
        "training_sources": len(record["source_sha256"]),
    }


def input_checksums():
    from fit_controls import checkpoint
    from model import POOLING

    required = [
        f"wasa_{name}.json"
        for name in (
            "v4_part1",
            "v4_part2",
            "v4_results",
            "v5_results",
            "ablation",
            "context_ablation",
            "uav_ablation",
            "pointer_ablation",
            "search_control",
            "count_control",
            "exact_gaps",
            "extensions",
            "heldout",
            "disjoint",
            "refits",
            "refit_training",
            "retraining",
            "insertion",
            "stop_time",
            "shifts",
            "lifetime_control",
            "survival_grid",
            "fleet_control",
            "grid_transfer",
            "merge_control",
            "message_probe",
            "concentration",
            "population",
            "concentration_disjoint",
            "population_disjoint",
            "urban_validation",
            "urban_geometry",
            "replication",
            "classical",
            "splits",
        )
    ]
    required.extend(
        (
            "summary.json",
            "train_v4_log.json",
            "wasa_validation.json",
            "wasa_v5_claim_audit.json",
            "wasa_v5_table_audit.json",
        )
    )
    required.extend(
        str(checkpoint(name, row).relative_to(RESULTS))
        for name, rows in load("wasa_refit_training")["policies"].items()
        for row in rows
        if not row["matches_all_mean"]
    )
    required.extend(f"checkpoints_v3/{name}_seed{seed}.pt" for name in (A, G, S) for seed in SEEDS)
    required.extend(
        f"checkpoints_paired/{name}_seed{seed}.pt" for name in POOLING for seed in SEEDS
    )
    return {path: hashlib.sha256((RESULTS / path).read_bytes()).hexdigest() for path in required}


def verify_or_write(path, doc, write):
    encoded = json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if write:
        path.write_text(encoded)
    elif not path.exists() or path.read_text() != encoded:
        raise ValueError(
            f"stale {path.name}. To refresh derived evidence, run python paper_data.py --write"
        )


def refresh(write=False):
    import torch

    import inference_audit
    import paired_report
    import relative_effects
    import split_sensitivity
    from analyze_replication import STATS, calculate, pool_inputs
    from audit_checkpoints import check as check_validation
    from audit_urban import verify_or_write as check_geometry
    from figure_data import publication_series
    from fit_controls import verify as verify_refits
    from model import POOLING

    torch.set_num_threads(1)
    v4, v5 = load("wasa_v4_results"), load("wasa_v5_results")
    blobs = [
        load("wasa_" + k)
        for k in (
            "search_control",
            "urban_validation",
            "shifts",
            "lifetime_control",
            "message_probe",
            "concentration_disjoint",
        )
    ]
    pools = pool_inputs()
    _, urban, shifts, life, _probe, concentration = blobs
    replication = load("wasa_replication")
    validation = load("wasa_validation")
    if (
        validation["seeds"] != SEEDS
        or check_validation(validation["by_model"]) != validation["summary"]
    ):
        raise ValueError("validation replay summaries differ")
    audit_new(pools, *blobs)
    stats = calculate()
    archive = compare_replay(v4, v5, replication, stats, urban, shifts)
    protocol = settings(v4, pools["mean"]["train"])
    protocol["cpu"] = {
        k: replication[k] for k in ("workers", "threads", "cpu", "torch", "numpy", "python")
    }
    protocol["validation"] = validation["summary"]
    refit_training = load("wasa_refit_training")
    protocol["refits"] = verify_refits(refit_training)
    if (
        protocol["refits"] != refit_training["summary"]
        or refit_training["learning_rates"] != protocol["training"]["learning_rates"]
    ):
        raise ValueError("wrong refit recipe or validation results")
    protocol["refit_provenance"] = refit_provenance(validation, refit_training)
    protocol["urban_geometry"] = check_geometry(urban, write)
    protocol["search"]["merge_control"] = load("wasa_merge_control")["budgets_prune_merge_swap"]
    # Cross-check the experimental design against the measured datasets.
    from run_fleet_control import N_CASES
    from run_search_control import INSTANCES, K
    from run_survival_grid import COUNT, ROUNDS

    for recorded, requested in (
        (blobs[0]["proposals"], K),
        (blobs[0]["instances"], INSTANCES),
        (validation["n_per_size"], protocol["training_validation_per_size"]),
        (stats["bootstrap_draws"], protocol["bootstrap_draws"]),
        (COUNT, protocol["lifetime"]["topologies"]),
        (ROUNDS, protocol["lifetime"]["rounds"]),
        (N_CASES, protocol["fleet_instances"]),
    ):
        close(recorded, requested)
    protocol["n_seeds"] = len(SEEDS)
    protocol["search"]["cluster_scale_cycle"] = load("wasa_count_control")["scale_cycle"]
    protocol["search"]["pooled_proposals"] = len(SEEDS) * blobs[0]["proposals"]
    protocol["concentration"] = {
        key: concentration[key]
        for key in (
            "receiver_m",
            "prefix_sizes",
            "uniform_cloud_seed0",
            "independent_pairs",
            "layer",
            "decision",
        )
    }
    population = load("wasa_population_disjoint")
    protocol["new_layouts"] = {
        name: load("wasa_" + name)["layout_seed0"] for name in ("heldout", "disjoint")
    }
    protocol["insertion_threshold_J"] = load("wasa_insertion")["tolerance_J"]
    protocol["quadrature"] = {key: population[key] for key in ("orders", "maximum_target_change")}
    protocol["factorial_checkpoints"] = len(SEEDS) * len(POOLING)
    protocol["training_replay"] = replay_counts(load("wasa_retraining"), refit_training)
    if protocol["training_replay"]["fits"] != (
        protocol["factorial_checkpoints"] + protocol["refits"]["policies"]
    ):
        raise ValueError("incomplete replication of seeded training")
    protocol["pooling_codes"] = POOLING
    protocol["paired_family_sizes"] = {name: len(family) for name, family in stats["tests"].items()}
    protocol["paired_family_sizes"]["factorial"] = sum(
        map(len, stats["tests"]["factorial"].values())
    )
    protocol["paired_contrasts"] = sum(protocol["paired_family_sizes"].values())
    split = split_sensitivity.analyze(stats, load("wasa_splits"))
    split["independent_check"] = inference_audit.verify(stats, split)
    ratios = relative_effects.verify_or_write(stats, split, write)
    protocol["relative_effects"] = {
        row["additive_contrast"]: {k: row[k] for k in ("effect_pct", "ci95_pct")}
        for row in ratios["estimates"].values()
    }
    protocol["split_sensitivity"] = split["summary"]
    protocol["restricted_life_gat"] = split["tests"]["life_single"][G + "_tnd25"]
    protocol["restricted_fnd"] = split["tests"]["life_matched"]["km_fnd"]
    if split["summary"]["total_contrasts"] != protocol["paired_contrasts"]:
        raise ValueError("missing tests from the split sensitivity analysis")
    tables, vals = manuscript_data(stats, *blobs, protocol)
    source = TEX.read_text()
    updated = render(source, tables, vals)
    report = {
        "protocol": protocol,
        "source_sha256": input_checksums(),
        "archived_tests_checked": archive["archived_paired_summaries"],
        "sources": {
            "figures": "wasa_figure_data.fig1 through fig5",
            "relative_effects": "wasa_relative_effects.estimates by additive contrast",
            "training_replay": "wasa_retraining.matches + wasa_refit_training.policies",
            "split_sensitivity": "wasa_splits.cross_size + wasa_split_sensitivity.summary",
            "refits": "wasa_refit_training + wasa_refits + wasa_statistics.tests.refit100 and refit500",
            "exact_gaps": "wasa_exact_gaps.by_layout_then_seed + wasa_statistics.tests.exact_gaps and exact_bounds",
            "extensions": "wasa_extensions.by_layout_then_seed + wasa_statistics.tests.extensions",
            "classical": "wasa_classical.scaling + wasa_classical.lifetime + wasa_fleet_control + joint urban rescoring",
            "scaling": "wasa_statistics.scaling.uniform + wasa_search_control.scenes + wasa_statistics.search_controls",
            "lifetime": "wasa_statistics.lifetime + wasa_lifetime_control.summary + wasa_survival_grid.summary",
            "sensitivity": "wasa_shifts.summary + wasa_grid_transfer.summary",
            "robustness": "wasa_statistics.scaling.clustered + wasa_shifts.summary + wasa_search_control.scenes + wasa_statistics.search_controls + wasa_grid_transfer.summary",
            "fleet": "wasa_statistics.fleet + wasa_fleet_control + wasa_grid_transfer.fleet",
            "control": "wasa_search_control.scenes + wasa_statistics.tests.control + wasa_insertion",
            "probes": "wasa_message_probe.summary",
            "insertion": "wasa_insertion.summary + wasa_statistics.tests.insertion",
            "stop_time": "wasa_stop_time.summary + wasa_statistics.tests.stop_time",
            "first_replication": "wasa_heldout.summary + wasa_statistics.tests.heldout",
            "independent_layouts": "wasa_disjoint.summary + wasa_statistics.tests.disjoint",
            "merge": "wasa_merge_control + wasa_statistics.tests.merge_control",
            "fluctuations": "wasa_concentration_disjoint.summary + wasa_concentration_disjoint.variance_500_minus_50",
            "population": "wasa_population_disjoint.summary + wasa_population_disjoint.tests + wasa_population_disjoint.maximum_target_change",
            "normalization": "wasa_statistics.pooling + wasa_statistics.tests.factorial",
            "urban": "wasa_urban_validation + wasa_urban_geometry + wasa_statistics.tests.urban + wasa_grid_transfer",
        },
        "quantities": vals,
        "source_lines": source_lines(updated),
        "latex_table_rows": tables,
    }
    figures = publication_series(stats, life, population, urban, load("wasa_grid_transfer"))
    series = RESULTS / "wasa_figure_data.json"
    verify_or_write(series, figures, write)
    report["figure_data_sha256"] = hashlib.sha256(series.read_bytes()).hexdigest()
    verify_or_write(RESULTS / "wasa_split_sensitivity.json", split, write)
    paired_report.verify_or_write(stats, write)
    paired_report.check_restricted_report(stats, split, write)
    verify_or_write(STATS, stats, write)
    verify_or_write(RESULTS / "wasa_archive_checks.json", archive, write)
    verify_or_write(REPORT, report, write)
    if write:
        TEX.write_text(updated)
    elif updated != source:
        raise ValueError("stale manuscript numbers. Run python paper_data.py --write")
    print(
        f"{archive['archived_paired_summaries']} archived statistical summaries, "
        f"{archive['compared']} replay checks, {len(tables)} tables, "
        f"{updated.count(chr(92) + 'result{')} inline values checked"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="regenerate evidence and all marked LaTeX values",
    )
    refresh(parser.parse_args().write)
