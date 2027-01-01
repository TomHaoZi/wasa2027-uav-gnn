"""A stronger classical comparator, varying cluster count within 16 starts.

Four starts at each of four scales of the original rule. All 16 use the same
restart streams as the fixed-rule comparison. There is no learning, test-set
choice of the scale, or access to a neural solution. The objective selects
the cheapest repaired proposal separately for each problem, before one JPR.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from baselines import kmeans_repair_tsp
from env import EnvConfig, UAVWSNEnv, make_instance
from experiment_cache import atomic_json, fingerprint, prepare
from jpr import refine_candidate
from run_search_control import INSTANCES, K, SCENES, SEEDS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "wasa_count_control.json"
CACHE = ROOT / "build" / "count_control"
SCALES = (1.0, 0.5, 1.5, 2.0)
CHUNK_SIZE = 5
W = "weighted_energy_J"


def counts(n):
    if n < 2 or K % len(SCALES):
        raise ValueError("need at least two sensors and equal numbers of starts")
    k0 = max(2, min(n, round(4.0 + 1.15 * math.sqrt(n))))
    return [max(2, min(n, round(scale * k0))) for scale in SCALES] * (K // len(SCALES))


def solve(inst, env, seed, index):
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    plans = []
    for j, k in enumerate(counts(int(inst.alive.sum()))):
        order = kmeans_repair_tsp(inst, env.cfg, k=k, seed=index + INSTANCES * (seed * K + j))
        m = env.evaluate(inst, order)
        if m["collection_ratio"] != 1:
            raise AssertionError("incomplete proposal")
        plans.append((order, m))
    values = [m[W] for _, m in plans]
    winner = int(np.argmin(values))
    run = refine_candidate(inst, env, *plans[winner])
    cpu_ms = (time.process_time_ns() - cpu) / 1e6
    wall_ms = (time.perf_counter_ns() - start) / 1e6
    after = run["jpr_m"]
    if after["collection_ratio"] != 1 or after[W] > values[winner]:
        raise AssertionError("JPR violated coverage or monotonicity")
    return {
        "candidate_costs_J": values,
        "chosen_index": winner,
        "proposal_order": list(map(int, plans[winner][0])),
        "refined_order": list(map(int, run["jpr_order"])),
        "refined_J": after[W],
        "cpu_ms": cpu_ms,
        "wall_ms": wall_ms,
    }


def cache_name(job):
    return CACHE / ("_".join(map(str, job)) + ".json")


def run(job):
    torch.set_num_threads(1)
    name, seed, start, stop = job
    n, layout, first = SCENES[name]
    env = UAVWSNEnv(EnvConfig())
    data = [
        solve(make_instance(n, env.cfg, seed=first + i, layout=layout), env, seed, i)
        for i in range(start, stop)
    ]
    path = cache_name(job)
    atomic_json(path, data)
    return path.stem


def collect():
    scenes = {}
    for name, (n, layout, first) in SCENES.items():
        rows = []
        for seed in SEEDS:
            raw = []
            for i in range(0, INSTANCES, CHUNK_SIZE):
                raw.extend(json.loads(cache_name((name, seed, i, i + CHUNK_SIZE)).read_text()))
            if len(raw) != INSTANCES:
                raise ValueError("incomplete count control")
            rows.append(raw)
        scenes[name] = {
            "n": n,
            "layout": layout,
            "instance_seed0": first,
            "cluster_counts": counts(n),
            "by_seed_and_instance": rows,
        }
    return {
        "seeds": SEEDS,
        "instances": INSTANCES,
        "proposals": K,
        "scale_cycle": SCALES,
        "numpy": np.__version__,
        "scenes": scenes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    jobs = [
        (case, seed, i, i + CHUNK_SIZE)
        for case in SCENES
        for seed in SEEDS
        for i in range(0, INSTANCES, CHUNK_SIZE)
    ]
    inputs = fingerprint(["run_count_control.py"], [], SEEDS, args.workers)
    missing = prepare(CACHE, [cache_name(j) for j in jobs], inputs, args.resume)
    pending = [j for j, needed in zip(jobs, missing, strict=True) if needed]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(run, j) for j in pending]
        for k, task in enumerate(as_completed(tasks), 1):
            print(f"{k}/{len(tasks)} {task.result()}", flush=True)
    atomic_json(OUT, collect())
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
