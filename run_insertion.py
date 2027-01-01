"""Independent 500-sensor insertion diagnostic. See docs/insertion.md."""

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
from insertion import InsertionCosts, W, TOL
from jpr import run_jpr_pipeline
from paired_stats import adjust_family, contrast
from run_count_control import counts, solve
from run_search_control import INSTANCES, K, SEEDS
from run_wasa_v5 import _load_model

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "build" / "insertion"
OUT = ROOT / "results" / "wasa_insertion.json"
N, FIRST = 500, 180000
METHODS = ("aero", "grid")


def path(job):
    return CACHE / f"{job[0]}_{job[1]}.json"


@lru_cache(None)
def frozen(seed):
    return _load_model("AeroGraph", seed, torch.device("cpu"))


def run(job):
    seed, i = job
    torch.set_num_threads(1)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    index = FIRST + i
    inst = make_instance(N, cfg, seed=index)
    neural = run_jpr_pipeline(
        frozen(seed), inst, cfg, env, k=K, rng_seed=2000000 + index + 1000 * seed
    )
    grid = solve(inst, env, seed, index)
    model = InsertionCosts(inst, env)
    result = dict(seed=seed, instance=index, selected_k=counts(N)[grid["chosen_index"]])
    for name, order, score in (
        ("aero", neural["jpr_order"], neural["jpr_m"][W]),
        ("grid", grid["refined_order"], grid["refined_J"]),
    ):
        result[name] = model.descend(order)
        if result[name]["initial"][W] != score:
            raise ArithmeticError("initial score differs")
    atomic_json(path(job), result)
    return path(job).stem


def verify(model, record, *, full=False):
    """Check all stored edits and both endpoints. Optionally repeat every search."""
    order = record["initial_order"].copy()
    metrics = model.score(order)
    if metrics != record["initial"]:
        raise ValueError("initial metrics differ")
    previous = metrics[W]
    for sensor, gap, measured in record["edits"]:
        if sensor in order or sensor not in model.lookup or not 0 <= gap <= len(order):
            raise ValueError("invalid move")
        order.insert(gap, sensor)
        if not (0 < measured < previous - TOL):
            raise ValueError("invalid change in score")
        previous = measured
    if order != record["final_order"] or previous != record["final"][W]:
        raise ValueError("inconsistent edit trail")
    if model.score(order) != record["final"]:
        raise ValueError("terminal metrics differ")
    best = model.best(order)
    if (None if best is None else best[2]) != record["next_delta_J"]:
        raise ValueError("incorrect terminal change")
    if best and best[2] < -TOL:
        raise ValueError("improving insertion still available")
    if full and model.descend(record["initial_order"]) != record:
        raise ValueError("insertion trajectory failed to reproduce")


def summarize(rows, *, full=False):
    if len(rows) != len(SEEDS) or any(len(row) != INSTANCES for row in rows):
        raise ValueError("incomplete insertion diagnostic")
    env = UAVWSNEnv(EnvConfig())
    for i in range(INSTANCES):
        model = InsertionCosts(make_instance(N, env.cfg, seed=FIRST + i), env)
        for seed in SEEDS:
            sample = rows[seed][i]
            if (sample["seed"], sample["instance"]) != (seed, FIRST + i) or sample[
                "selected_k"
            ] not in counts(N):
                raise ValueError("invalid layout, restart or cluster count")
            for name in METHODS:
                verify(model, sample[name], full=full)
    summary, arrays = {}, {}
    for name in METHODS:
        summary[name] = {}
        for stage in ("initial", "final"):
            scores = np.array([[row[name][stage][W] for row in runs] for runs in rows])
            arrays[name, stage] = scores
            samples = [row[name] for runs in rows for row in runs]
            summary[name][stage] = {
                "mean_J": float(scores.mean()),
                "sd_J": float(scores.mean(axis=1).std(ddof=1)),
                "heads": float(np.mean([len(row[stage + "_order"]) for row in samples])),
                "uav_J": float(np.mean([row[stage]["uav_energy_J"] for row in samples])),
                "weighted_radio_J": float(
                    env.cfg.w_wsn * np.mean([row[stage]["node_energy_J"] for row in samples])
                ),
            }
        summary[name]["mean_insertions"] = float(np.mean([len(row["edits"]) for row in samples]))
        summary[name]["improved_runs"] = sum(bool(row["edits"]) for row in samples)
        summary[name]["saving_pct"] = float(
            100 * (1 - arrays[name, "final"].mean() / arrays[name, "initial"].mean())
        )
    difference = {
        stage: arrays["aero", stage] - arrays["grid", stage] for stage in ("initial", "final")
    }
    difference["change"] = difference["final"] - difference["initial"]
    return {
        "n": N,
        "first_instance": FIRST,
        "seeds": SEEDS,
        "instances": INSTANCES,
        "proposals": K,
        "grid_counts": counts(N),
        "tolerance_J": TOL,
        "summary": summary,
        "tests": adjust_family({name: contrast(v) for name, v in difference.items()}),
        "by_seed_and_instance": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="replay every accepted insertion and recheck local optimality",
    )
    args = parser.parse_args()
    if args.verify:
        data = json.loads(OUT.read_text())
        if summarize(data["by_seed_and_instance"], full=True) != data:
            raise ValueError("inconsistent insertion results")
        print("All insertion decisions and final marginal costs reproduced.")
        return
    jobs = [(s, i) for i in range(INSTANCES) for s in SEEDS]
    inputs = fingerprint(
        ["run_insertion.py", "insertion.py", "run_count_control.py", "docs/insertion.md"],
        ["AeroGraph"],
        SEEDS,
        args.workers,
    )
    mask = prepare(CACHE, [path(j) for j in jobs], inputs, args.resume)
    pending = [j for j, needed in zip(jobs, mask, strict=True) if needed]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, j) for j in pending]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"{i}/{len(pending)} {future.result()}", flush=True)
    rows = [[json.loads(path((s, i)).read_text()) for i in range(INSTANCES)] for s in SEEDS]
    atomic_json(OUT, summarize(rows))
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
