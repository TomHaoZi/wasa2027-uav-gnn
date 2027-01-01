"""Compare proposal sources with the same number of starts and the same JPR.

K-means keeps its standard repair and tour optimization on *each* start.
No model selection, ranking by ground truth or model fitting on the test set.
The final JPR is called just once per method, on its best initial cover.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from baselines import run_baseline
from env import EnvConfig, UAVWSNEnv, make_instance
from exact_small import exact_cover_tour
from experiment_cache import atomic_json, fingerprint, prepare
from jpr import refine_candidate, run_jpr_pipeline
from run_wasa_v5 import SEEDS, _load_model, paired_wilcoxon

OUT = Path(__file__).resolve().parent / "results" / "wasa_search_control.json"
CACHE = OUT.parents[1] / "build" / "control"
K = 16
INSTANCES = 50
SCENES = {
    "uniform15": (15, "uniform", 80000),
    "clustered15": (15, "clustered", 81000),
    "uniform30": (30, "uniform", 13000),
    "uniform50": (50, "uniform", 15000),
    "clustered50": (50, "clustered", 35000),
    "uniform100": (100, "uniform", 20000),
    "clustered100": (100, "clustered", 40000),
    "uniform200": (200, "uniform", 30000),
    "clustered200": (200, "clustered", 50000),
    "uniform300": (300, "uniform", 40000),
    "uniform500": (500, "uniform", 60000),
}
METRICS = (
    "proposal_J",
    "refined_J",
    "heads",
    "wall_ms",
    "cpu_ms",
    "uav_J",
    "balanced_node_J",
    "length_m",
)


def kmeans_search(inst, env, seed, i):
    # First proposal for seed 0 agrees with the published one-start baseline.
    proposals = [
        run_baseline("kmeans_repair_tsp", inst, env, seed=i + INSTANCES * (seed * K + j))
        for j in range(K)
    ]
    winner = min(proposals, key=lambda p: p["weighted_energy_J"])
    return refine_candidate(inst, env, winner["order"], winner)


def cache_name(job):
    return CACHE / ("_".join(map(str, job)) + ".json")


def run_block(job):
    scenario, seed, start, stop = job
    n, layout, first = SCENES[scenario]
    torch.set_num_threads(1)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    model = _load_model("AeroGraph", seed, torch.device("cpu"))
    results = []
    for i in range(start, stop):
        inst = make_instance(n, cfg, seed=first + i, layout=layout)
        rng = 70000 + seed * 10000 + n * 17 + (1000 if layout == "clustered" else 0) + i
        row = {}
        methods = ["aero", "kmeans"]
        if (seed + i) % 2:
            methods.reverse()
        for name in methods:
            tic = time.perf_counter()
            cpu = time.process_time()
            if name == "aero":
                run = run_jpr_pipeline(model, inst, cfg, env, k=K, rng_seed=rng)
            else:
                run = kmeans_search(inst, env, seed, i)
            cpu_ms = 1000 * (time.process_time() - cpu)
            ms = 1000 * (time.perf_counter() - tic)
            before, after = run["raw_m"], run["jpr_m"]
            if (
                after["collection_ratio"] != 1
                or after["weighted_energy_J"] > before["weighted_energy_J"]
            ):
                raise AssertionError("JPR invariant failed")
            row[name] = {
                "proposal_J": before["weighted_energy_J"],
                "refined_J": after["weighted_energy_J"],
                "heads": after["n_ch"],
                "wall_ms": ms,
                "cpu_ms": cpu_ms,
                "uav_J": after["uav_energy_J"],
                "balanced_node_J": after["node_energy_J"],
                "length_m": after["route_length_m"],
            }
        if n == 15 and seed == 0:
            row["exact"] = exact_cover_tour(inst, cfg)
        results.append(row)
    path = cache_name(job)
    atomic_json(path, results)
    return path.stem


def summarize(data):
    """Arrays are indexed by training/restart seed, then by topology."""
    block = {}
    refined = {}
    for name in ("aero", "kmeans"):
        by_seed = {}
        summary = {}
        for key in METRICS:
            x = np.array([[row[name][key] for row in rows] for rows in data])
            if x.shape != (len(SEEDS), INSTANCES):
                raise ValueError("missing seed-instance pairs")
            by_seed[key] = x.tolist()
            summary[key] = float(x.mean())
            summary[key + "_std"] = float(x.mean(axis=1).std(ddof=1))
            if key == "refined_J":
                refined[name] = x
        block[name] = {"summary": summary, "by_seed_and_instance": by_seed}
    a, b = refined["aero"], refined["kmeans"]
    paired = paired_wilcoxon(a.mean(axis=0), b.mean(axis=0))
    # Paired percentile interval conditional on the five checkpoints.
    diff = (a - b).mean(axis=0)
    draws = np.random.default_rng(1771).choice(diff, (10000, INSTANCES), replace=True)
    paired["delta_J"] = float(diff.mean())
    paired["delta_ci95_J"] = np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist()
    block["aero_vs_kmeans"] = paired
    if "exact" in data[0][0]:
        block["exact"] = [row["exact"] for row in data[0]]
        opt = np.array([row["optimum_J"] for row in block["exact"]])
        for name, matrix in refined.items():
            if np.any(matrix < opt - 1e-6):
                raise ArithmeticError("feasible heuristic below the exact optimum")
            gaps = 100 * (matrix / opt - 1)
            block[name]["summary"].update(
                gap_pct=float(gaps.mean()),
                gap_pct_std=float(gaps.mean(axis=1).std(ddof=1)),
                optimum_hits=int((np.abs(matrix - opt) < 1e-6).sum()),
                max_gap_pct=float(gaps.max()),
            )
    return block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="reuse finished blocks from the same run")
    args = parser.parse_args()
    size = 10
    starts = range(0, INSTANCES, size)
    jobs = [(case, seed, i, i + size) for case in SCENES for seed in SEEDS for i in starts]
    inputs = fingerprint([], ["AeroGraph"], SEEDS, args.workers)
    missing = prepare(CACHE, [cache_name(j) for j in jobs], inputs, args.resume)
    pending = [j for j, needed in zip(jobs, missing, strict=True) if needed]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, name in enumerate(pool.map(run_block, pending), 1):
            print(f"{k}/{len(pending)} {name}", flush=True)
    outputs = {
        (case, seed, i): json.loads(cache_name((case, seed, i, end)).read_text())
        for case, seed, i, end in jobs
    }
    out = {
        "seeds": SEEDS,
        "proposals": K,
        "instances": INSTANCES,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "workers": args.workers,
        "threads": 1,
        "bootstrap": {"replicates": 10000, "seed": 1771, "confidence": 0.95},
        "scenes": {},
    }
    for name, (n, layout, first) in SCENES.items():
        data = [[row for i in starts for row in outputs[name, seed, i]] for seed in SEEDS]
        out["scenes"][name] = dict(n=n, layout=layout, instance_seed0=first, **summarize(data))
    atomic_json(OUT, out, indent=2)


if __name__ == "__main__":
    main()
