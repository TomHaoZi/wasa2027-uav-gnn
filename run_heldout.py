"""Independent layout check. See docs/heldout.md for the fixed analysis."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from env import EnvConfig, UAVWSNEnv, make_instance
from experiment_cache import atomic_json, fingerprint, prepare
from jpr import run_jpr_pipeline
from paired_stats import adjust_family, contrast
from run_count_control import solve, counts
from run_search_control import INSTANCES, K, SEEDS, kmeans_search
from run_wasa_v5 import _load_model

ROOT = Path(__file__).resolve().parent
FIRST = {"uniform": 160000, "clustered": 170000}
DISJOINT = {"uniform": 10160000, "clustered": 10170000}
COHORTS = {"heldout": FIRST, "disjoint": DISJOINT}
N = 100
METHODS = ("aero", "fixed", "grid")
W = "weighted_energy_J"
STEP = 5


@lru_cache(None)
def frozen(seed):
    return _load_model("AeroGraph", seed, torch.device("cpu"))


def name(job):
    return ROOT / "build" / job[0] / ("_".join(map(str, job[1:])) + ".json")


def run(job):
    cohort, layout, seed, start, stop = job
    torch.set_num_threads(1)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    model = frozen(seed)
    rows = []
    for i in range(start, stop):
        index = COHORTS[cohort][layout] + i
        inst = make_instance(N, cfg, seed=index, layout=layout)
        neural = run_jpr_pipeline(
            model, inst, cfg, env, k=K, rng_seed=1000000 + index + 1000 * seed
        )
        fixed = kmeans_search(inst, env, seed, index)
        grid = solve(inst, env, seed, index)
        row = {"layout_seed": index}
        for key, r in (("aero", neural), ("fixed", fixed)):
            row[key] = {
                "cost_J": r["jpr_m"][W],
                "order": list(map(int, r["jpr_order"])),
                "proposal_J": r["raw_m"][W],
            }
        row["grid"] = {
            "cost_J": grid["refined_J"],
            "order": grid["refined_order"],
            "proposal_J": min(grid["candidate_costs_J"]),
            "selected_k": counts(N)[grid["chosen_index"]],
        }
        rows.append(row)
    dest = name(job)
    atomic_json(dest, rows)
    return dest.stem


def summarize(raw, cohort="heldout"):
    starts = COHORTS[cohort]
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    summary, tests, deltas = {}, {}, {}
    for layout, first in starts.items():
        section = raw[layout]
        if len(section) != len(SEEDS) or any(len(seed) != INSTANCES for seed in section):
            raise ValueError("missing layouts")
        deployments = [
            make_instance(N, cfg, seed=first + i, layout=layout) for i in range(INSTANCES)
        ]
        summary[layout] = {}
        costs = {}
        for method in METHODS:
            x = np.empty((len(SEEDS), INSTANCES))
            for s, seed in enumerate(section):
                for i, row in enumerate(seed):
                    r = row[method]
                    order = r["order"]
                    if row["layout_seed"] != first + i or len(order) != len(set(order)):
                        raise ValueError("bad layout or repeated head")
                    if not order or min(order) < 0 or max(order) >= N:
                        raise ValueError("out of bounds")
                    result = env.evaluate(deployments[i], order)
                    if result["collection_ratio"] != 1 or not (0 < r["cost_J"] <= r["proposal_J"]):
                        raise ValueError("failed coverage or increased cost")
                    if not np.isclose(result[W], r["cost_J"], rtol=1e-11, atol=1e-8):
                        raise ValueError("stored cost fails rescoring")
                    x[s, i] = r["cost_J"]
            costs[method] = x
            summary[layout][method] = {
                "mean_J": float(x.mean()),
                "sd_J": float(x.mean(axis=1).std(ddof=1)),
            }
        for ref in METHODS[1:]:
            deltas[layout, ref] = costs["aero"] - costs[ref]
            tests[layout + "_" + ref] = contrast(deltas[layout, ref])
            summary[layout][ref]["aero_saving_pct"] = float(
                100 * (1 - costs["aero"].mean() / costs[ref].mean())
            )
    for ref in METHODS[1:]:
        tests["interaction_" + ref] = contrast(deltas["clustered", ref] - deltas["uniform", ref])
    return {
        "n": N,
        "layout_seed0": starts,
        "seeds": SEEDS,
        "proposals": K,
        "instances_per_layout": INSTANCES,
        "grid_counts": counts(N),
        "summary": summary,
        "tests": adjust_family(tests),
        "by_seed_and_instance": raw,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cohort", choices=tuple(COHORTS), default="heldout")
    args = parser.parse_args()
    cohort = args.cohort
    output = ROOT / "results" / f"wasa_{cohort}.json"
    jobs = [
        (cohort, layout, s, i, i + STEP)
        for layout in COHORTS[cohort]
        for s in SEEDS
        for i in range(0, INSTANCES, STEP)
    ]
    inputs = fingerprint(
        ["run_heldout.py", "run_count_control.py", "docs/heldout.md"],
        ["AeroGraph"],
        SEEDS,
        args.workers,
    )
    mask = prepare(ROOT / "build" / cohort, [name(j) for j in jobs], inputs, args.resume)
    remaining = [j for j, needed in zip(jobs, mask, strict=True) if needed]
    with ProcessPoolExecutor(args.workers) as pool:
        for k, part in enumerate(pool.map(run, remaining), 1):
            print(f"{k}/{len(remaining)} {part}", flush=True)
    rows = {
        layout: [
            [
                row
                for i in range(0, INSTANCES, STEP)
                for row in json.loads(name((cohort, layout, s, i, i + STEP)).read_text())
            ]
            for s in SEEDS
        ]
        for layout in COHORTS[cohort]
    }
    atomic_json(output, summarize(rows, cohort))
    print(output, flush=True)


if __name__ == "__main__":
    main()
