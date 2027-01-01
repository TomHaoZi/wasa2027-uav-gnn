"""Five-seed classical controls on the same scaling and lifetime layouts.

Each run stores the actual order. Seed zero reproduces the earlier single
reference, but every seed is evaluated independently, even for greedy cover.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from baselines import run_baseline
from env import EnvConfig, UAVWSNEnv, make_instance
from experiment_cache import atomic_json, fingerprint, prepare
from run_replication import BASELINES, CPU, KM, SEEDS, SUITES, record, timed
from run_search_control import INSTANCES, K
from run_wasa_v4_part2 import _sim_lifetime_one

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "wasa_classical.json"
CACHE = ROOT / "build" / "classical"
LIFE = "lifetime"
CHUNK = 2


def classical_seed(seed, index):
    """Use proposal zero of the corresponding 16-start stream."""
    return index + INSTANCES * K * seed


def methods(case):
    n, layout, _ = SUITES[case]
    return [
        name
        for name, key in BASELINES.items()
        if key != "offline_ils" or (layout == "uniform" and n <= 50)
    ]


def scaling_row(case, seed, i):
    n, layout, first = SUITES[case]
    env = UAVWSNEnv(EnvConfig())
    inst = make_instance(n, env.cfg, seed=first + i, layout=layout)
    launch = classical_seed(seed, i)
    row = {}
    for name in methods(case):
        m, elapsed = timed(run_baseline, BASELINES[name], inst, env, seed=launch)
        row[name] = {**record(m), "order": list(map(int, m["order"])), **elapsed}
    return row


def lifetime_row(seed, i):
    cfg = EnvConfig(node_energy=50.0)
    env = UAVWSNEnv(cfg)
    base = make_instance(100, cfg, seed=50000 + i)
    orders = []

    def planner(inst, t):
        key = seed * 10000 + i * 100 + t
        m = run_baseline(BASELINES[KM], inst, env, seed=key)
        if m["collection_ratio"] != 1:
            raise ValueError("infeasible lifetime plan")
        orders.append(list(map(int, m["order"])))
        return orders[-1]

    metrics = _sim_lifetime_one(
        KM, base, cfg, env, None, CPU, topo_idx=i, planner=planner
    )
    return {**metrics, "orders": orders}


def cache_name(job):
    return CACHE / ("_".join(map(str, job)) + ".json")


def worker(job):
    torch.set_num_threads(1)
    case, seed, start = job
    rows = [
        lifetime_row(seed, i) if case == LIFE else scaling_row(case, seed, i)
        for i in range(start, start + CHUNK)
    ]
    atomic_json(cache_name(job), rows)
    return cache_name(job).stem


def collate(workers):
    def collect(case, seed):
        count = 20 if case == LIFE else INSTANCES
        return [
            row
            for i in range(0, count, CHUNK)
            for row in json.loads(cache_name((case, seed, i)).read_text())
        ]

    return {
        "seeds": SEEDS,
        "workers": workers,
        "threads": 1,
        "numpy": np.__version__,
        "scaling_init": "i + 50 * 16 * s",
        "lifetime_init": "10000 * s + 100 * i + t (t starts at one)",
        "scaling": {
            case: {
                "n": n,
                "layout": layout,
                "instance_seed0": first,
                "by_seed_and_instance": [collect(case, s) for s in SEEDS],
            }
            for case, (n, layout, first) in SUITES.items()
        },
        "lifetime": {
            "instance_seed0": 50000,
            "by_seed_and_instance": [collect(LIFE, s) for s in SEEDS],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--resume", action="store_true", help="reuse complete local shards"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("positive worker count required")
    tasks = [
        (case, s, i)
        for case in (*SUITES, LIFE)
        for s in SEEDS
        for i in range(0, 20 if case == LIFE else INSTANCES, CHUNK)
    ]
    np.random.default_rng(2027).shuffle(tasks)
    inputs = fingerprint(
        [
            "run_classical.py",
            "run_replication.py",
            "run_wasa_v4_part2.py",
            "run_wasa_v4_part1.py",
        ],
        [],
        SEEDS,
        args.workers,
    )
    missing = prepare(CACHE, [cache_name(j) for j in tasks], inputs, args.resume)
    todo = [job for job, pending in zip(tasks, missing, strict=True) if pending]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(worker, job) for job in todo]
        for i, future in enumerate(as_completed(jobs), 1):
            print(f"{i}/{len(jobs)} {future.result()}", flush=True)
    atomic_json(OUT, collate(args.workers))
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
