"""Controlled parameter sweeps and out-of-distribution tests at 100 sensors.

For a weight sweep a fixed policy cannot see the objective coefficient. Reuse
its actual proposals, and rescore each tour under the new coefficient before
selecting an incumbent. The same applies to the classical proposal bank.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from baselines import run_baseline
from experiment_cache import atomic_json, fingerprint, prepare
from env import EnvConfig, UAVWSNEnv, make_instance
from jpr import refine_candidate, stratified_parallel_rollouts
from model import collate_instances
from paired_stats import adjust_family, contrast
from run_search_control import INSTANCES, K
from run_wasa_v4_part2 import evaluate_with_wind
from run_wasa_v5 import SEEDS, _load_model

OUT = Path(__file__).resolve().parent / "results" / "wasa_shifts.json"
CACHE = OUT.parents[1] / "build" / "shifts"
WEIGHTS = {f"w{v}": v for v in (25, 50, 100, 200)}
SENSITIVITY = (*WEIGHTS, "R180", "R260")
STRESS = ("pre", "mid", "wind", "burst")
COST = "weighted_energy_J"


def shared_replan(inst, env, model, seed, i):
    """Use one external prefix to ensure the two planners face identical demand."""
    initial = run_baseline("greedy_tsp", inst, env, seed=i)["order"]
    prefix = initial[: max(1, len(initial) // 2)]
    _, served = env.assign_clusters(inst, prefix)
    phase1 = env.evaluate(inst, prefix, return_to_depot=False, active_mask=served)
    remaining = inst.alive & ~served
    ids = np.flatnonzero(remaining)
    count = min(max(0, len(ids) - 1), round(0.2 * len(ids)))
    fail = np.random.default_rng(77000 + i).choice(ids, size=count, replace=False)
    remaining[fail] = False
    # This experiment permits only unserved surviving sensors as relay heads.
    residual = replace(inst, alive=remaining)
    start = inst.pos[prefix[-1]]
    output = {
        "common_cost_J": phase1[COST],
        "prefix_heads": len(prefix),
        "failed": count,
        "remaining": int(remaining.sum()),
    }
    if not remaining.any():
        raise ValueError("empty replanning problem")
    t = time.process_time_ns()
    k = run_baseline(
        "kmeans_repair_tsp", residual, env, seed=500 + seed * INSTANCES + i, start_pos=start
    )
    output["km_cpu_ms"] = (time.process_time_ns() - t) / 1e6
    t = time.process_time_ns()
    batch = collate_instances([residual], env.cfg, torch.device("cpu"))
    start_t = torch.as_tensor(start, dtype=torch.float32)[None]
    order = model.rollout_batch(batch, env.cfg, greedy=True, init_uav_pos=start_t)[0][0]
    a = env.evaluate(residual, order, start_pos=start)
    output["aero_cpu_ms"] = (time.process_time_ns() - t) / 1e6
    for name, r in (("aero", a), ("km", k)):
        if r["collection_ratio"] != 1:
            raise ValueError("failed to cover the residual task")
        output[name + "_single_J"] = phase1[COST] + r[COST]
    return output


def bank(inst, env, model, seed, i, offset):
    proposals, _ = stratified_parallel_rollouts(
        model, inst, env.cfg, env, k=K, rng_seed=offset + seed * 1000 + i
    )
    greedy = stratified_parallel_rollouts(model, inst, env.cfg, env, k=1, rng_seed=i)[0][0][0]
    km = [
        run_baseline("kmeans_repair_tsp", inst, env, seed=i + INSTANCES * (seed * K + j))["order"]
        for j in range(K)
    ]
    return {"aero": (greedy, [order for order, _ in proposals]), "km": (km[0], km)}


def score_bank(inst, env, proposals, wind=None):
    result = {}

    def score(order):
        m = (
            env.evaluate(inst, order)
            if wind is None
            else evaluate_with_wind(env, inst, order, wind)
        )
        if m["collection_ratio"] != 1:
            raise ValueError("incomplete collection")
        return m

    for name, (single, orders) in proposals.items():
        # Wind alters realized cost only. The constructor and JPR use still air.
        ranked = [(o, env.evaluate(inst, o)) for o in orders]
        best = min(ranked, key=lambda p: p[1][COST])
        tour = refine_candidate(inst, env, *best)["jpr_order"]
        measured = score(tour)
        result[name + "_single_J"] = score(single)[COST]
        result[name + "_full_J"] = measured[COST]
        result[name + "_uav_J"] = measured["uav_energy_J"]
        result[name + "_node_J"] = measured["node_energy_J"]
        result[name + "_heads"] = measured["n_ch"]
    return result


@torch.no_grad()
def block(job):
    seed, start, stop = job
    torch.set_num_threads(1)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    model = _load_model("AeroGraph", seed, torch.device("cpu"))
    rng_b = np.random.default_rng(68000)
    wind_angles = np.random.default_rng(66000).uniform(0, 2 * np.pi, INSTANCES)
    rows = []
    for i in range(stop):
        burst = np.where(
            rng_b.random(100) < 0.2,
            rng_b.uniform(4.5e6, 6e6, 100),
            rng_b.uniform(0.5e6, 1.5e6, 100),
        )
        if i < start:
            continue
        row = {}
        inst = make_instance(100, cfg, seed=60000 + i)
        for radius in (180, 220, 260):
            radio = UAVWSNEnv(replace(cfg, g2g_range=float(radius)))
            proposals = bank(inst, radio, model, seed, i, 95000)
            if radius == 220:
                for w in WEIGHTS.values():
                    scenario = UAVWSNEnv(replace(cfg, w_wsn=float(w)))
                    row[f"w{w}"] = score_bank(inst, scenario, proposals)
            else:
                row[f"R{radius}"] = score_bank(inst, radio, proposals)
        uniform = make_instance(100, cfg, seed=20000 + i)
        row["mid"] = shared_replan(uniform, env, model, seed, i)
        angle = wind_angles[i]
        vec = 8 * np.array([np.cos(angle), np.sin(angle)])
        for name, condition, offset, wind in (
            ("pre", make_instance(100, cfg, seed=20200 + i, fail_ratio=0.2), 35000, None),
            ("wind", uniform, 45000, vec),
            ("burst", replace(uniform, data=burst), 55000, None),
        ):
            row[name] = score_bank(
                condition, env, bank(condition, env, model, seed, i, offset), wind
            )
        rows.append(row)
    return rows


def cache_name(job):
    return CACHE / ("_".join(map(str, job)) + ".json")


def record(job):
    rows = block(job)
    output = cache_name(job)
    atomic_json(output, rows)
    return output.stem


def summarize(raw):
    summary = {}
    tests = {}
    for case in SENSITIVITY + STRESS:
        m = {k: np.asarray(v) for k, v in raw[case].items()}
        output = {}
        for k, x in m.items():
            if x.shape != (5, 50) or not np.isfinite(x).all():
                raise ValueError("expected 250 finite observations")
            output[k] = float(x.mean())
            output[k + "_std"] = float(x.mean(axis=1).std(ddof=1))
        if case == "mid":
            for k in ("common_cost_J", "remaining", "failed", "prefix_heads"):
                if not np.all(m[k] == m[k][0]):
                    raise ValueError("replanning inputs changed across seeds")
            method = "single"
        else:
            w = WEIGHTS.get(case, EnvConfig().w_wsn)
            for name in ("aero", "km"):
                np.testing.assert_allclose(
                    m[name + "_full_J"], m[name + "_uav_J"] + w * m[name + "_node_J"]
                )
            method = "full"
        tests[case] = contrast(m["aero_" + method + "_J"] - m["km_" + method + "_J"])
        output["saving_pct"] = 100 * (
            1 - output["aero_" + method + "_J"] / output["km_" + method + "_J"]
        )
        summary[case] = output
    return summary, adjust_family(tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="reuse completed blocks")
    args = parser.parse_args()
    tasks = [(s, i, i + 5) for s in SEEDS for i in range(0, INSTANCES, 5)]
    inputs = fingerprint(
        ["run_shifts.py", "run_wasa_v4_part2.py", "run_wasa_v4_part1.py"],
        ["AeroGraph"],
        SEEDS,
        args.workers,
    )
    missing = prepare(CACHE, [cache_name(job) for job in tasks], inputs, args.resume)
    pending = [job for job, needed in zip(tasks, missing, strict=True) if needed]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, key in enumerate(pool.map(record, pending), 1):
            print(f"{i}/{len(pending)} {key}", flush=True)
    data = {job: json.loads(cache_name(job).read_text()) for job in tasks}
    rows = [[item for i in range(0, INSTANCES, 5) for item in data[s, i, i + 5]] for s in SEEDS]
    raw = {
        case: {k: [[item[case][k] for item in seed] for seed in rows] for k in rows[0][0][case]}
        for case in SENSITIVITY + STRESS
    }
    summary, tests = summarize(raw)
    result = {
        "seeds": SEEDS,
        "proposals": K,
        "topologies": INSTANCES,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "summary": summary,
        "aero_minus_km": tests,
        "by_seed_and_instance": raw,
    }
    atomic_json(OUT, result, indent=2)
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
