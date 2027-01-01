"""Validate and summarize paired observations without rerunning solvers."""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from paired_stats import (
    BOOTSTRAP_SEED,
    DRAWS,
    adjust_family,
    contrast,
    factorial,
    holm,
    robustness,
)
from run_replication import BASELINES, FLEET, KM, LIFETIME, METHODS, SEEDS, SUITES

A, G, S = METHODS
RESULTS = Path(__file__).resolve().parent / "results"
STATS = RESULTS / "wasa_statistics.json"
W = "weighted_energy_J"


def load(name):
    return json.loads((RESULTS / ("wasa_" + name + ".json")).read_text())


def matrix(rows, *keys, n=50, fixed=False):
    def get(item):
        for key in keys:
            item = item[key]
        return item

    x = np.asarray([[get(row) for row in seed] for seed in rows], dtype=float)
    if x.shape != (1 if fixed else 5, n) or not np.isfinite(x).all():
        raise ValueError(f"invalid shape/values in {keys}: {x.shape}")
    return x


def summary(observations):
    out = {}
    for name, values in observations.items():
        x = np.array(values)
        out[name] = float(x.mean())
        if x.shape[0] > 1:
            out[name + "_std"] = float(x.mean(axis=1).std(ddof=1))
    return out


def benchmark_metrics(block, *, classical=False, fixed=False):
    metrics = {
        "cost_J": W,
        "heads": "n_ch",
        "uav_J": "uav_energy_J",
        "balanced_node_J": "node_energy_J",
        "length_m": "route_length_m",
    }
    results = {}
    keys = ("base",) if classical else ("raw", "full")
    for key in keys:
        prefix = () if classical else (key,)
        fields = {
            output: matrix(block, *prefix, source, fixed=fixed)
            for source, output in metrics.items()
        }
        np.testing.assert_allclose(
            fields[W],
            fields["uav_energy_J"] + 100 * fields["node_energy_J"],
            rtol=1e-11,
        )
        if key in ("base", "full"):
            for t in ("cpu_ms", "wall_ms"):
                fields[t] = matrix(block, t, fixed=fixed)
                if np.any(fields[t] <= 0):
                    raise ValueError("nonpositive timing")
        results[key] = summary(fields)
    if classical:
        return results["base"]
    raw = matrix(block, "raw", "cost_J")
    polished = matrix(block, "two_opt_J")
    full = matrix(block, "full", "cost_J")
    if np.any(polished > raw) or np.any(full > polished):
        raise ValueError("accepted a worse tour")
    results["two_opt"] = summary({W: polished})
    if "ps_J" in block[0][0]:
        ps = matrix(block, "ps_J")
        if np.any(ps > raw):
            raise ValueError("PS increased cost")
        results["ps"] = summary({W: ps})
    return results


def scaling(replay, control, classical):
    results = {"uniform": {}, "clustered": {}}
    tests, cost_ps, timing = {}, {}, {}
    single, traditional, archived = {}, {}, {}
    for case, (n, layout, first) in SUITES.items():
        b = replay[case]
        if (b["n"], b["layout"], b["instance_seed0"]) != (n, layout, first):
            raise ValueError(f"wrong layouts for {case}")
        base = classical[case]
        archived[case] = {
            name: benchmark_metrics(
                [[item[name] for item in b["baselines"]]], classical=True, fixed=True
            )
            for name in b["baselines"][0]
        }
        baselines = {
            name: benchmark_metrics(
                [[item[name] for item in seed] for seed in base], classical=True
            )
            for name in base[0][0]
        }
        neural = {}
        for name in METHODS:
            neural[name] = {}
            for k in b["neural"][0][0][name]:
                block = [[item[name][k] for item in seed] for seed in b["neural"]]
                neural[name][k] = benchmark_metrics(block)
        results[layout][str(n)] = {"baselines": baselines, "neural": neural}
        a = matrix(b["neural"], A, "K16", "full", "cost_J")
        ctrl = control[case]
        # Identical starts and models in two different evaluation jobs.
        np.testing.assert_allclose(a, ctrl["aero"]["by_seed_and_instance"]["refined_J"], rtol=1e-11)
        km = matrix(base, KM, "cost_J")
        tests[case + "_km"] = contrast(a - km)
        raw = matrix(b["neural"], A, "K1", "raw", "cost_J")
        single[case + "_km"] = contrast(raw - km)
        for name in baselines:
            if name != KM:
                traditional[case + "_" + BASELINES[name]] = contrast(
                    a - matrix(base, name, "cost_J")
                )
        cost_ps[case] = contrast(a - matrix(b["neural"], A, "K16", "ps_J"))
        for alt in (G, S):
            single[case + "_" + alt] = contrast(
                raw - matrix(b["neural"], alt, "K1", "raw", "cost_J")
            )
            tests[case + "_" + alt] = contrast(
                a - matrix(b["neural"], alt, "K16", "full", "cost_J")
            )
            cpu = matrix(b["neural"], A, "K16", "cpu_ms") - matrix(
                b["neural"], alt, "K16", "cpu_ms"
            )
            timing[case + "_" + alt] = contrast(cpu)
    return (
        results,
        archived,
        {
            "scaling": adjust_family(tests),
            "single": adjust_family(single),
            "classical": adjust_family(traditional),
            "full_vs_ps": adjust_family(cost_ps),
            "cpu": adjust_family(timing),
        },
    )


def grid_comparisons(scaling, count_control):
    """Other neural constructors against the same varied-count reference as AeroGraph."""
    quality, timing = {}, {}
    for case, block in scaling.items():
        if block["layout"] != "uniform":
            continue
        grid = count_control["scenes"][case]["by_seed_and_instance"]
        cpu = matrix(grid, "cpu_ms")
        cost = matrix(grid, "refined_J")
        for policy in METHODS:
            tag = case + "_" + policy
            results = block["neural"]
            if policy != A:
                quality[tag] = contrast(matrix(results, policy, "K16", "full", "cost_J") - cost)
            timing[tag] = contrast(matrix(results, policy, "K16", "cpu_ms") - cpu)
    return adjust_family(quality), adjust_family(timing)


def lifetime_summary(rows, fixed=False):
    m = {
        key: matrix(rows, key, n=20, fixed=fixed)
        for key in (
            "fnd",
            "tnd10",
            "tnd25",
            "alive_r20",
            "low_bat_ch_rate_pct",
            "mean_ch_res_e",
            "mean_max_drain_pct",
        )
    }
    curve = np.array([[r["alive_curve"] for r in seed] for seed in rows])
    if np.any(np.diff(curve, axis=-1) > 0) or curve.shape[2] != 40:
        raise ValueError("invalid survival curve")
    np.testing.assert_array_equal(curve[:, :, 19], m["alive_r20"])
    for metric, threshold in zip(("fnd", "tnd10", "tnd25"), (99, 90, 75)):
        dropped = curve <= threshold
        crossings = np.where(dropped.any(axis=-1), dropped.argmax(axis=-1) + 1, 41)
        np.testing.assert_array_equal(crossings, m[metric])
    m["alive_r30"] = curve[:, :, 29]
    return dict(**summary(m), alive_curve=curve.mean(axis=(0, 1)).tolist()), m


def lifetime(data, classical):
    archived = lifetime_summary(data[KM], fixed=True)[0]
    results, values = {}, {}
    for name in LIFETIME:
        rows = classical if name == KM else data[name]
        results[name], values[name] = lifetime_summary(rows, fixed=name in BASELINES and name != KM)
    tests = {
        k: contrast(values[A + "+JPR"][k] - values[KM][k])
        for k in ("fnd", "tnd10", "tnd25", "alive_r20", "low_bat_ch_rate_pct")
    }
    single = {
        name + "_" + k: contrast(values[A][k] - values[name][k])
        for name in (KM, G, S)
        for k in ("fnd", "tnd10", "tnd25", "alive_r20", "alive_r30")
    }
    return results, archived, adjust_family(tests), adjust_family(single)


def fleet(data, fixed):
    results, archived, tests = {}, {}, {}
    for n in ("200", "300"):
        results[n] = {}
        for m in (2, 3, 4):
            case = n + "_" + str(m)
            arrays = {}
            for method in FLEET:
                arrays[method] = {
                    key: np.array([seed[k] for seed in data[case][method]])
                    for k, key in (("cost_J", W), ("makespan_s", "makespan_s"))
                }
                for x in arrays[method].values():
                    if x.shape != (1 if method == KM else 5, 30) or np.any(x <= 0):
                        raise ValueError("invalid fleet data")
            archived[case] = summary(arrays[KM])
            # The matched fleet run retained the first tour in every seed.
            rows = fixed["by_case_seed_layout_sector"][case]
            for key, field, reduce in (
                (W, "first_J", np.sum),
                ("makespan_s", "first_s", np.max),
            ):
                z = np.array(
                    [[[sector[field] for sector in layout] for layout in seed] for seed in rows]
                )
                if z.shape != (5, 30, m) or not np.isfinite(z).all() or (z <= 0).any():
                    raise ValueError("incomplete first-proposal sector scores")
                values = reduce(z, axis=-1)
                np.testing.assert_allclose(values[0], arrays[KM][key][0], rtol=1e-11)
                arrays[KM][key] = values
                tests[case + "_" + key] = contrast(arrays[A][key] - values)
            results[n][f"M{m}"] = {
                "baselines": {KM: summary(arrays[KM])},
                "neural": {name: {"s8_jpr": summary(arrays[name])} for name in METHODS},
            }
    return results, archived, adjust_family(tests)


def matched_fleet(raw, replay, sectors, reference="K-means-S8+JPR"):
    from run_fleet_control import CASES, N_CASES, K, collate

    if raw["seeds"] != SEEDS or raw["proposals_per_sector"] != K or raw["topologies"] != N_CASES:
        raise ValueError("inconsistent fleet experiment configuration")
    tests = {}
    for n, m in CASES:
        case = f"{n}_{m}"
        rows = collate(n, m, raw["by_case_seed_layout_sector"][case])
        policy = replay[case][A]
        ref = replay[case][KM][0]
        means = {}
        for key, field in (("cost_J", W), ("makespan_s", "makespan_s")):
            # The first start of restart seed zero must reproduce the
            # original benchmark using the same partitions, instance by instance.
            np.testing.assert_allclose(rows["first_" + key], ref[key], rtol=1e-11)
            obs = np.asarray([s[key] for s in policy])
            tests[case + "_" + field] = contrast(obs - rows[key])
            means[field] = rows[key]
        sectors[str(n)][f"M{m}"]["baselines"][reference] = summary(means)
    return adjust_family(tests)


def check_transfer(transfer, shifts, urban, fixed):
    """Rebuild the grid tests and verify identical first-start sector observations."""
    from run_grid_transfer import INSTANCES, K, summarize

    if (transfer["seeds"], transfer["proposals"], transfer["topologies"]) != (
        SEEDS,
        K,
        INSTANCES,
    ):
        raise ValueError("unexpected grid transfer design")
    fields = ("first_J", "first_s", "sensors", "bits")
    grid = transfer["fleet"]["by_case_seed_layout_sector"]
    base = fixed["by_case_seed_layout_sector"]
    if base.keys() != grid.keys():
        raise ValueError("missing sector combinations")
    for case, layouts in grid.items():
        for seed, control in zip(layouts, base[case], strict=True):
            for layout, other in zip(seed, control, strict=True):
                for sector, ref in zip(layout, other, strict=True):
                    if any(sector[k] != ref[k] for k in fields):
                        raise ValueError(f"inconsistent first proposal in {case}")
    observed = summarize(
        transfer["by_seed_and_instance"],
        shifts["by_seed_and_instance"],
        urban["by_seed_and_instance"],
    )
    if observed != (transfer["summary"], transfer["tests"]):
        raise ValueError("grid transfer summaries differ")
    return observed[1]


def operators(data):
    stages = ["raw_k1", "plus_2opt", "plus_prune", "plus_merge", "plus_swap", "s16_jpr"]
    results, tests = {}, {}
    for layout in ("uniform", "clustered"):
        obs = {stage: np.array([seed[stage] for seed in data[layout]]) for stage in stages}
        results[layout] = {k: summary({W: x}) for k, x in obs.items()}
        for src, dest in pairwise(stages):
            tests[layout + "_" + dest] = contrast(obs[dest] - obs[src])
    return results, adjust_family(tests)


def merge_control(operators):
    from run_merge_control import LIMITS, summarize
    from run_merge_control import SUITES as MERGE_SUITES

    doc = load("merge_control")
    if (
        doc["seeds"] != SEEDS
        or doc["instance_seed0"] != MERGE_SUITES
        or doc["budgets_prune_merge_swap"] != {k: list(v) for k, v in LIMITS.items()}
        or (doc["n"], doc["k"]) != (100, 1)
    ):
        raise ValueError("inconsistent operator settings")
    rows = doc["by_layout_seed_instance"]
    results, tests = summarize(rows)
    if (results, tests) != (doc["summary"], doc["full_minus_extra_swap"]):
        raise ValueError("operator summary differs from observations")
    for layout in MERGE_SUITES:
        for stage, field in (
            ("raw_k1", "raw_J"),
            ("plus_2opt", "polished_J"),
            ("plus_swap", "full_J"),
        ):
            values = [record[stage] for record in operators[layout]]
            np.testing.assert_allclose(matrix(rows[layout], field), values, rtol=1e-11)
    return results, tests


def control_tests(scenes):
    tests = {}
    timing = {}
    stages = {}
    for name, b in scenes.items():
        rows = [b[method]["by_seed_and_instance"] for method in ("aero", "kmeans")]
        for obs in rows:
            np.testing.assert_allclose(
                obs["refined_J"],
                np.asarray(obs["uav_J"]) + 100 * np.asarray(obs["balanced_node_J"]),
                rtol=1e-11,
            )
            if np.any(np.asarray(obs["refined_J"]) > obs["proposal_J"]):
                raise ValueError("refinement increased energy")
        tests[name] = contrast(np.subtract(*(o["refined_J"] for o in rows)))
        timing[name] = contrast(np.subtract(*(o["cpu_ms"] for o in rows)))
        before = np.subtract(*(o["proposal_J"] for o in rows))
        after = np.subtract(*(o["refined_J"] for o in rows))
        stages[name + "_proposal"] = contrast(before)
        stages[name + "_change"] = contrast(after - before)
        np.testing.assert_allclose(tests[name]["ci95"], b["aero_vs_kmeans"]["delta_ci95_J"])
    return adjust_family(tests), adjust_family(timing), adjust_family(stages)


def pool_inputs():
    from run_paired_ablation import POOLS

    return {
        flag: json.loads((RESULTS / filename).read_text()) for flag, (_, filename) in POOLS.items()
    }


def pooling(docs):
    from model import POOLING
    from run_paired_ablation import COUNT, POOLS, SCALES, TRAIN

    data = {str(n): {} for n in SCALES}
    for flag, (names, _) in POOLS.items():
        doc = docs[flag]
        if doc["train"] != TRAIN or doc["seeds"] != SEEDS or doc["instance_count"] != COUNT:
            raise ValueError("inconsistent pooling experiment")
        for n, block in doc["uniform"].items():
            if block["instance_seed0"] != 10000 + int(n) * 100:
                raise ValueError("ablation layouts differ")
            for name in names:
                values = np.asarray(block[name]["by_seed_and_instance_J"])
                if (
                    values.shape != (len(SEEDS), COUNT)
                    or not np.isfinite(values).all()
                    or (values <= 0).any()
                ):
                    raise ValueError("invalid greedy cost matrix")
                data[n][POOLING[name]] = values
    costs = {n: {code: summary({W: v}) for code, v in rows.items()} for n, rows in data.items()}
    return costs, factorial(data)


def sensitivity_checks(families):
    """Also pool every contrast for a conservative study-wide sensitivity analysis."""
    checks = robustness(families)
    flat = {}
    for family, tests in families.items():
        if family == "factorial":
            tests = {n + "_" + k: entry for n, case in tests.items() for k, entry in case.items()}
        for key, item in tests.items():
            flat[family, key] = item
    for field, label in (("p_exact", "signed_rank"), ("p_sign", "sign")):
        adjusted = holm({key: record[field] for key, record in flat.items()})
        for (family, key), p in adjusted.items():
            result = checks[family][key]
            if p < result[label + "_p_holm"]:
                raise ValueError(
                    "pooled correction less conservative than within-family adjustment"
                )
            result[label + "_p_holm_all"] = p
    return checks


def diagnostic_tests(shifts):
    """Always rebuild contrasts from raw rows, including in standalone analysis."""
    from run_lifetime_control import summarize as sum_life
    from run_message_probe import summarize as sum_probe
    from run_shifts import summarize as sum_shifts

    tests = {}
    for name, doc, func, key in [
        ("life_matched", load("lifetime_control"), sum_life, "aero_minus"),
        ("shifts", shifts, sum_shifts, "aero_minus_km"),
    ]:
        observed = func(doc["by_seed_and_instance"])
        if observed != (doc["summary"], doc[key]):
            raise ValueError("summary differs from raw data in " + key)
        tests[name] = observed[1]
    probe = load("message_probe")
    observed = sum_probe(probe["by_seed_and_instance"])
    if observed != (
        probe["summary"],
        probe["sum_vs_mean"],
        probe["pointer_slope_sum_vs_mean"],
    ):
        raise ValueError("encoder or pointer diagnostic mismatch")
    tests["messages"], tests["slope"] = observed[1:]
    return tests


def population_tests(tests):
    from run_concentration import DISJOINT, FIRST, PAIRS, RECEIVERS, SIZES, summarize
    from run_population import summarize as summarize_population

    populations = {}
    for suffix, seed in (("", FIRST), ("_disjoint", DISJOINT)):
        name = "concentration" + suffix
        fluctuations = load(name)
        observed = summarize(fluctuations["by_seed_and_pair"])
        if (
            fluctuations["seeds"] != SEEDS
            or fluctuations["receiver_m"] != RECEIVERS
            or fluctuations["prefix_sizes"] != list(SIZES)
            or fluctuations["uniform_cloud_seed0"] != seed
            or fluctuations["independent_pairs"] != PAIRS
            or observed != (fluctuations["summary"], fluctuations["variance_500_minus_50"])
        ):
            raise ValueError("inconsistent conditional variance diagnostic for " + name)
        tests[name] = observed[1]
        name = "population" + suffix
        population = load(name)
        result = summarize_population(population["observations"], fluctuations)
        if result != population:
            raise ValueError("population error check failed in " + name)
        tests[name] = result["tests"]
        populations[name] = result["summary"]
    return populations


def calculate():
    from classical_analysis import verify_classical
    from count_analysis import compare_counts
    from run_exact_gaps import verify as verify_gaps
    from run_extensions import verify as verify_extensions
    from run_heldout import summarize as summarize_heldout
    from run_insertion import summarize as summarize_insertion
    from run_refits import references as refit_references
    from run_refits import summarize as summarize_refits
    from run_stop_time import measure as measure_stop_time
    from run_survival_grid import summarize as summarize_survival

    replay, ctrl, urban = (load(x) for x in ("replication", "search_control", "urban_validation"))
    if any(d["seeds"] != SEEDS for d in (replay, ctrl, urban)):
        raise ValueError("unexpected seeds")
    grid = load("count_control")
    classical, km_life, km_urban = verify_classical(load("classical"), replay, grid, urban)
    archived = {}
    scaled, archived["scaling"], tests = scaling(replay["scaling"], ctrl["scenes"], classical)
    repeated, archived["lifetime"], tests["lifetime"], tests["life_single"] = lifetime(
        replay["lifetime"], km_life
    )
    fixed, transfer, shifts = (load(s) for s in ("fleet_control", "grid_transfer", "shifts"))
    sectors, archived["fleet"], tests["fleet"] = fleet(replay["fleet"], fixed)
    tests["grid_transfer"] = check_transfer(transfer, shifts, urban, fixed)
    tests["fleet_matched"] = matched_fleet(fixed, replay["fleet"], sectors)
    tests["fleet_grid"] = matched_fleet(transfer["fleet"], replay["fleet"], sectors, "Grid-S8+JPR")
    stages, tests["operators"] = operators(replay["operators"])
    merge, tests["merge_control"] = merge_control(replay["operators"])
    tests["control"], tests["control_cpu"], tests["control_stages"] = control_tests(ctrl["scenes"])
    search, count_tests = compare_counts(grid, ctrl["scenes"], replay["scaling"], KM)
    tests["grid_neural"], tests["grid_cpu"] = grid_comparisons(replay["scaling"], grid)
    tests.update(count_tests)
    gaps = verify_gaps(load("exact_gaps"), ctrl, grid)
    tests["exact_gaps"] = gaps["tests"]
    tests["exact_bounds"] = gaps["bound_tests"]
    extensions = verify_extensions(load("extensions"), gaps)
    tests["extensions"] = extensions["tests"]
    cohorts = {}
    for name in ("heldout", "disjoint"):
        raw = load(name)
        observed = summarize_heldout(raw["by_seed_and_instance"], name)
        if observed != raw:
            raise ValueError("held-out deployment results differ in " + name)
        tests[name] = observed["tests"]
        cohorts[name] = observed["summary"]
    insertion = load("insertion")
    observed = summarize_insertion(insertion["by_seed_and_instance"])
    if observed != insertion:
        raise ValueError("insertion results differ")
    tests["insertion"] = observed["tests"]
    stop_time = measure_stop_time(search=False)
    if stop_time != load("stop_time"):
        raise ValueError("stop time records differ from the simulated prefixes")
    tests["stop_time"] = stop_time["tests"]
    refits = load("refits")
    observed = summarize_refits(
        refits["by_case_method_seed_layout"], refit_references(), load("refit_training")
    )
    if observed != refits:
        raise ValueError("seeded initialization results differ")
    tests.update(observed["tests"])
    survival = load("survival_grid")
    observed = summarize_survival(survival["by_seed_and_instance"])
    if observed != survival:
        raise ValueError("16-start trajectory checks failed")
    tests["life_grid"] = observed["tests"]
    populations = population_tests(tests)
    costs, tests["factorial"] = pooling(pool_inputs())
    r = {
        **urban["by_seed_and_instance"],
        "km_joint_J": km_urban["by_seed_and_instance_J"],
    }
    tests["urban"] = adjust_family(
        {k: contrast(np.subtract(r["aero_joint_J"], r[k])) for k in ("km_joint_J", "km16_joint_J")}
    )
    tests.update(diagnostic_tests(shifts))
    return {
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "pooling": costs,
        **populations,
        "search_controls": search,
        "exact_gaps": gaps["summary_pp"],
        "extensions": extensions["summary_pp"],
        "grid_transfer": transfer["summary"],
        **cohorts,
        "life_grid": survival["summary"],
        "insertion": insertion["summary"],
        "stop_time": stop_time["summary"],
        "refits": refits["summary"],
        "sensitivity_checks": sensitivity_checks(tests),
        "archived_baselines": archived,
        "urban_single": km_urban,
        "scaling": scaled,
        "lifetime": repeated,
        "fleet": sectors,
        "operators": stages,
        "merge_control": merge,
        "tests": tests,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    doc = json.dumps(calculate(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.write:
        STATS.write_text(doc)
    elif not STATS.exists() or STATS.read_text() != doc:
        raise ValueError("stale statistics, run python analyze_replication.py --write")
    print(
        "Checked seed-level summaries, energy identities, paired contrasts and survival endpoints."
    )


if __name__ == "__main__":
    main()
