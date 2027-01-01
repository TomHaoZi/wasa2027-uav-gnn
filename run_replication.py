"""Re-evaluate frozen models, retaining paired observations and timing scopes.

The published archives contain aggregate values. This independent replay never
overwrites them. Both refinement methods can consume the same raw rollout. CPU
times cover each complete call, including final scoring, excluding model loads.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from baselines import run_baseline
from env import EnvConfig, UAVWSNEnv, make_instance
from jpr import refine_candidate, run_jpr_pipeline
from experiment_cache import atomic_json, fingerprint, prepare
from run_search_control import INSTANCES, SCENES
from run_wasa_v4_part2 import _sim_lifetime_one
from run_wasa_v5 import (
    SEEDS,
    _job_jpr_ablation,
    _job_multiuav_base,
    _job_multiuav_neural,
    _load_model,
)

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "build" / "replication"
OUT = ROOT / "results" / "wasa_replication.json"
SUITES = {k: v for k, v in SCENES.items() if v[0] > 15}
METHODS = ("AeroGraph", "GAT-DRL", "Seq2Seq-RL")
KM = "K-means-Repair+2opt"
BASELINES = {
    KM: "kmeans_repair_tsp",
    "Greedy+2opt": "greedy_tsp",
    "ACO-Joint": "aco_joint",
    "Offline-ILS (Ref.)": "offline_ils",
}
CPU = torch.device("cpu")


@lru_cache(None)
def model_for(name, seed):
    return _load_model(name, seed, CPU)


def timed(func, /, *args, **kwargs):
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    result = func(*args, **kwargs)
    cpu_ms = (time.process_time_ns() - cpu) / 1e6
    wall_ms = (time.perf_counter_ns() - start) / 1e6
    return result, {"cpu_ms": cpu_ms, "wall_ms": wall_ms}


def record(metrics):
    if metrics["collection_ratio"] != 1:
        raise AssertionError("incomplete coverage")
    return {
        "cost_J": float(metrics["weighted_energy_J"]),
        "heads": int(metrics["n_ch"]),
        "uav_J": float(metrics["uav_energy_J"]),
        "balanced_node_J": float(metrics["node_energy_J"]),
        "length_m": float(metrics["route_length_m"]),
    }


def run_neural(model, name, inst, env, seed, i, n, layout):
    rng = 70000 + seed * 10000 + n * 17 + (1000 if layout == "clustered" else 0) + i
    out = {}
    budgets = (1, 4, 8, 16) if name == METHODS[0] and (layout, n) == ("uniform", 50) else (1, 16)
    for k in budgets:
        r, elapsed = timed(run_jpr_pipeline, model, inst, env.cfg, env, k=k, rng_seed=rng)
        if r["jpr_m"]["weighted_energy_J"] > r["raw_m"]["weighted_energy_J"]:
            raise AssertionError("refinement increased cost")
        item = {
            "raw": record(r["raw_m"]),
            "two_opt_J": float(r["two_opt_m"]["weighted_energy_J"]),
            "full": record(r["jpr_m"]),
            **elapsed,
        }
        if k == 16:
            ps = refine_candidate(inst, env, r["raw_order"], r["raw_m"], legacy_v4=True)
            item["ps_J"] = float(ps["jpr_m"]["weighted_energy_J"])
        out[f"K{k}"] = item
    return out


def scaling_chunk(case, seed, start, stop):
    n, layout, first = SUITES[case]
    env = UAVWSNEnv(EnvConfig())
    rows = []
    for i in range(start, stop):
        inst = make_instance(n, env.cfg, seed=first + i, layout=layout)
        row = {}
        # Rotate which model runs first, using exactly the same topology.
        shift = (i + seed) % len(METHODS)
        for name in METHODS[shift:] + METHODS[:shift]:
            row[name] = run_neural(model_for(name, seed), name, inst, env, seed, i, n, layout)
        rows.append(row)
    return rows


def baseline_chunk(case, start, stop):
    n, layout, first = SUITES[case]
    env = UAVWSNEnv(EnvConfig())
    rows = []
    for i in range(start, stop):
        inst = make_instance(n, env.cfg, seed=first + i, layout=layout)
        row = {}
        for name, code in BASELINES.items():
            if code == "aco_joint" and n == 500:
                continue
            if code == "offline_ils" and (layout != "uniform" or n > 50):
                continue
            result, elapsed = timed(run_baseline, code, inst, env, seed=i)
            row[name] = {**record(result), **elapsed}
        rows.append(row)
    return rows


def lifetime_chunk(name, seed, start, stop):
    cfg = EnvConfig(node_energy=50.0)
    env = UAVWSNEnv(cfg)
    policy = None if name in BASELINES else model_for(name.split("+")[0], seed)
    return [
        _sim_lifetime_one(
            name,
            make_instance(100, cfg, seed=50000 + i),
            cfg,
            env,
            policy,
            CPU,
            n_rounds=40,
            topo_idx=i,
        )
        for i in range(start, stop)
    ]


def operator_run(layout, seed):
    result = _job_jpr_ablation(
        {"layout": layout, "seed": seed, "seed0": 20000 if layout == "uniform" else 40000}
    )
    return result["per_instance"]


def fleet_run(n, m, name, seed):
    job = {"n": n, "m_uav": m, "name": name, "seed": seed}
    if name == KM:
        result = _job_multiuav_base(job)
        prefix = ""
    else:
        result = _job_multiuav_neural(job)
        prefix = "s8_jpr_"
    return {"cost_J": result[prefix + "per_inst_J"], "makespan_s": result[prefix + "per_inst_T"]}


LIFETIME = (KM, "Greedy+2opt", "ACO-Joint", *METHODS, "AeroGraph+JPR")
FLEET = (KM, *METHODS)
CHUNK_SIZE = 5


def jobs():
    for layout in ("uniform", "clustered"):
        for seed in SEEDS:
            yield operator_run, (layout, seed)
    for name in LIFETIME:
        for seed in [0] if name in BASELINES else SEEDS:
            for start in range(0, 20, CHUNK_SIZE):
                yield lifetime_chunk, (name, seed, start, start + CHUNK_SIZE)
    for case in SUITES:
        for start in range(0, INSTANCES, CHUNK_SIZE):
            yield baseline_chunk, (case, start, start + CHUNK_SIZE)
    for n in (200, 300):
        for m in (2, 3, 4):
            for name in FLEET:
                for seed in [0] if name == KM else SEEDS:
                    yield fleet_run, (n, m, name, seed)
    # Mix sizes to reduce variation from changing host load.
    remaining = [
        (scaling_chunk, (case, seed, i, i + CHUNK_SIZE))
        for seed in SEEDS
        for i in range(0, INSTANCES, CHUNK_SIZE)
        for case in SUITES
    ]
    np.random.default_rng(2027).shuffle(remaining)
    yield from remaining


def cache_name(fn, args):
    return CACHE / ("_".join([fn.__name__, *map(str, args)]) + ".json")


def do_one(fn, args):
    torch.set_num_threads(1)
    data = fn(*args)
    path = cache_name(fn, args)
    atomic_json(path, data)
    return path.stem


def read(fn, *args):
    return json.loads(cache_name(fn, args).read_text())


def collate(workers):
    def flatten(fn, count, *args):
        return [r for i in range(0, count, CHUNK_SIZE) for r in read(fn, *args, i, i + CHUNK_SIZE)]

    benchmarks = {
        case: {
            "n": n,
            "layout": layout,
            "instance_seed0": first,
            "baselines": flatten(baseline_chunk, INSTANCES, case),
            "neural": [flatten(scaling_chunk, INSTANCES, case, s) for s in SEEDS],
        }
        for case, (n, layout, first) in SUITES.items()
    }
    lifetime = {
        name: [flatten(lifetime_chunk, 20, name, s) for s in ([0] if name in BASELINES else SEEDS)]
        for name in LIFETIME
    }
    fleet = {
        f"{n}_{m}": {
            name: [read(fleet_run, n, m, name, s) for s in ([0] if name == KM else SEEDS)]
            for name in FLEET
        }
        for n in (200, 300)
        for m in (2, 3, 4)
    }
    operators = {lay: [read(operator_run, lay, s) for s in SEEDS] for lay in ("uniform", "clustered")}
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            cpu,
        )
    return {
        "seeds": SEEDS,
        "workers": workers,
        "threads": 1,
        "cpu": cpu,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "scaling": benchmarks,
        "lifetime": lifetime,
        "fleet": fleet,
        "operators": operators,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse complete chunks from the same run and code in build/replication",
    )
    args = parser.parse_args()
    tasks = list(jobs())
    inputs = fingerprint(
        ["run_replication.py", "run_wasa_v4_part2.py", "run_wasa_v4_part1.py"],
        METHODS,
        SEEDS,
        args.workers,
    )
    missing = prepare(CACHE, [cache_name(fn, a) for fn, a in tasks], inputs, args.resume)
    pending = [j for j, needed in zip(tasks, missing, strict=True) if needed]
    print(f"{len(pending)} jobs, {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(do_one, fn, a) for fn, a in pending]
        for i, f in enumerate(as_completed(futures), 1):
            name = f.result()
            print(f"{i}/{len(futures)} {name}", flush=True)
    atomic_json(OUT, collate(args.workers))
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
