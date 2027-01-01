"""Repeat the lifetime comparison with the full 16-start budget.

Every run starts from the same positions, charges and demands. Strategies
induce their own subsequent survivor sets. Preserve every route for replay.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from env import EnvConfig, UAVWSNEnv, make_instance
from experiment_cache import atomic_json, fingerprint, prepare
from jpr import run_jpr_pipeline
from paired_stats import adjust_family, contrast
from run_count_control import solve
from run_search_control import K, SEEDS, kmeans_search
from run_wasa_v4_part2 import _sim_lifetime_one
from run_wasa_v5 import _load_model

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "build" / "survival_grid"
OUT = ROOT / "results" / "wasa_survival_grid.json"
N, FIRST, COUNT, ROUNDS = 100, 50000, 20, 40
METHODS = ("aero", "fixed", "grid")
ENDPOINTS = ("fnd", "tnd10", "tnd25", "alive_r20", "alive_r30")
CPU = torch.device("cpu")


@lru_cache(None)
def model_for(seed):
    return _load_model("AeroGraph", seed, CPU)


def cache_name(job):
    return CACHE / ("_".join(map(str, job)) + ".json")


def trajectory(method, seed, i, stored=None):
    cfg = EnvConfig(node_energy=50.0)
    env = UAVWSNEnv(cfg)
    inst = make_instance(N, cfg, seed=FIRST + i)
    orders = []

    def planner(current, r):
        # K-means uses index + 50*(16*seed + j), 0 <= j < 16.
        # Separate all (layout, round, seed, start) streams across this suite.
        index = 2000000 + 10000 * r + i
        if stored is not None:
            order = stored[r - 1]
        elif current.alive.sum() == 1:
            order = np.flatnonzero(current.alive).tolist()
        elif method == "aero":
            run = run_jpr_pipeline(
                model_for(seed),
                current,
                cfg,
                env,
                k=K,
                rng_seed=1000000 + 10000 * r + 100 * seed + i,
            )
            order = run["jpr_order"]
        elif method == "fixed":
            order = kmeans_search(current, env, seed, index)["jpr_order"]
        elif method == "grid":
            order = solve(current, env, seed, index)["refined_order"]
        else:
            raise ValueError(method)
        if (
            not order
            or min(order) < 0
            or max(order) >= N
            or len(set(order)) != len(order)
            or not current.alive[order].all()
        ):
            raise ValueError("invalid head set")
        orders.append(list(map(int, order)))
        return order

    row = _sim_lifetime_one(
        method, inst, cfg, env, None, CPU, n_rounds=ROUNDS, topo_idx=i, planner=planner
    )
    row["orders"] = orders
    return row


def run(job):
    torch.set_num_threads(1)
    seed, i = job
    rows = {m: trajectory(m, seed, i) for m in METHODS}
    path = cache_name(job)
    atomic_json(path, rows)
    return path.stem


def summarize(data, replay=True):
    summary, tests, arrays = {}, {}, {}
    for method in METHODS:
        rows = data[method]
        if len(rows) != len(SEEDS) or any(len(row) != COUNT for row in rows):
            raise ValueError("incomplete survival study")
        if replay:
            for s, seed in enumerate(rows):
                for i, row in enumerate(seed):
                    if trajectory(method, s, i, stored=row["orders"]) != row:
                        raise ValueError(f"lifetime route replay differs for {method}/{s}/{i}")
        curves = np.asarray([[r["alive_curve"] for r in seed] for seed in rows])
        if curves.shape != (5, COUNT, ROUNDS) or np.any(np.diff(curves, axis=-1) > 0):
            raise ValueError("invalid survival history")
        obs = {"alive_r20": curves[:, :, 19], "alive_r30": curves[:, :, 29]}
        summary[method] = {"alive_curve": curves.mean(axis=(0, 1)).tolist()}
        for key, bound in zip(ENDPOINTS[:3], (99, 90, 75), strict=True):
            hit = curves <= bound
            obs[key] = np.where(hit.any(-1), hit.argmax(-1) + 1, ROUNDS + 1)
            np.testing.assert_array_equal(obs[key], [[r[key] for r in seed] for seed in rows])
            summary[method][key + "_censored"] = int(np.count_nonzero(~hit.any(-1)))
        for key in ENDPOINTS:
            x = obs[key]
            summary[method][key] = float(x.mean())
            summary[method][key + "_std"] = float(x.mean(axis=1).std(ddof=1))
            arrays[method, key] = x
            if method != "aero":
                tests[method + "_" + key] = contrast(arrays["aero", key] - x)
    return {
        "seeds": SEEDS,
        "nodes": N,
        "topologies": COUNT,
        "instance_seed0": FIRST,
        "rounds": ROUNDS,
        "proposals": K,
        "summary": summary,
        "tests": adjust_family(tests),
        "by_seed_and_instance": data,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    jobs = [(s, i) for s in SEEDS for i in range(COUNT)]
    inputs = fingerprint(
        [
            "run_survival_grid.py",
            "run_count_control.py",
            "run_wasa_v4_part2.py",
            "run_wasa_v4_part1.py",
        ],
        ["AeroGraph"],
        SEEDS,
        args.workers,
    )
    mask = prepare(CACHE, [cache_name(job) for job in jobs], inputs, args.resume)
    pending = [job for job, missing in zip(jobs, mask, strict=True) if missing]
    with ProcessPoolExecutor(args.workers) as pool:
        tasks = [pool.submit(run, task) for task in pending]
        for j, result in enumerate(as_completed(tasks), 1):
            print(f"{j}/{len(tasks)} {result.result()}", flush=True)
    raw = {job: json.loads(cache_name(job).read_text()) for job in jobs}
    data = {m: [[raw[s, i][m] for i in range(COUNT)] for s in SEEDS] for m in METHODS}
    atomic_json(OUT, summarize(data))
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
