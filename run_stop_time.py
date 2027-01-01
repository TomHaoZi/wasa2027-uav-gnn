"""Measure setup-time sensitivity after JPR on the 500-sensor insertion cohort.

The ordinary run optimizes each delay separately and checks against a prefix of
the published zero-delay trace. The paper build reconstructs the same scores
from those prefixes. See docs/stop_time.md for the fixed protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from env import EnvConfig, UAVWSNEnv, make_instance
from experiment_cache import atomic_json
from insertion import InsertionCosts, TOL, W
from paired_stats import adjust_family, contrast
from run_insertion import FIRST, INSTANCES, K, METHODS, N, OUT as SOURCE, SEEDS

OUT = Path(__file__).resolve().parent / "results" / "wasa_stop_time.json"
SECONDS = (0, 0.5, 1, 2, 5)


def setup_cost(model, seconds):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("time must be finite and nonnegative")
    return seconds * model.env.cfg.p_hover


def prefix(trace, penalty):
    """Stop at the *first* rejection, even if a later edit saved more."""
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("invalid setup cost")
    order = trace["initial_order"].copy()
    previous = trace["initial"][W]
    for sensor, gap, score in trace["edits"]:
        if not math.isfinite(score) or not 0 < score < previous - TOL:
            raise ValueError("zero-delay edits must decrease the objective")
        if score - previous + penalty >= -TOL:
            break
        if sensor in order or not 0 <= gap <= len(order):
            raise ValueError("invalid reference edit")
        order.insert(gap, sensor)
        previous = score
    return order, previous


def optimize(model, initial, seconds):
    """Search from the initial order without consulting any reference moves."""
    penalty = setup_cost(model, seconds)
    tour = list(initial)
    base = model.score(tour)[W]
    edits = []
    while True:
        best = model.best(tour)
        if best is None or best[2] + penalty >= -TOL:
            return tour, edits
        new, gap, change = best
        tour.insert(gap, new)
        actual = model.score(tour)[W]
        delta = actual - base + penalty
        if delta >= -TOL or not math.isclose(delta, change + penalty, abs_tol=1e-7, rel_tol=1e-9):
            raise ArithmeticError("penalized marginal and full scores differ")
        edits.append([new, gap, actual])
        base = actual


def evaluate(model, trace, seconds, *, search):
    penalty = setup_cost(model, seconds)
    start = trace["initial_order"]
    tour, base = prefix(trace, penalty)
    n = len(tour) - len(start)
    if search and optimize(model, start, seconds) != (tour, trace["edits"][:n]):
        raise ValueError("direct search differs from its predicted prefix")
    if seconds == 0 and (tour != trace["final_order"] or base != trace["final"][W]):
        raise ValueError("zero-delay results differ from insertion study")
    if model.score(tour)[W] != base:
        raise ValueError("prefix failed independent rescoring")
    best = model.best(tour)
    next_change = None if best is None else best[2] + penalty
    if best and next_change < -TOL:
        raise ValueError("an improving insertion remains")
    if n < len(trace["edits"]):
        sensor, gap, rejected = trace["edits"][n]
        if (
            not best
            or best[:2] != (sensor, gap)
            or not math.isclose(rejected - base + penalty, next_change, rel_tol=1e-9, abs_tol=1e-7)
        ):
            raise ValueError("first rejected insertion differs")
    return {
        "initial_J": trace["initial"][W] + penalty * len(start),
        "final_J": base + penalty * len(tour),
        "initial_heads": len(start),
        "final_heads": len(tour),
        "accepted": n,
        "next_delta_J": next_change,
    }


def layout(args):
    i, runs, search = args
    env = UAVWSNEnv(EnvConfig())
    inst = make_instance(N, env.cfg, seed=FIRST + i)
    model = InsertionCosts(inst, env)
    output = []
    for seed, row in enumerate(runs):
        if (row["instance"], row["seed"]) != (FIRST + i, seed):
            raise ValueError("incorrect deployment or policy seed")
        item = {"seed": seed, "instance": FIRST + i}
        for name in METHODS:
            trace = row[name]
            if model.score(trace["initial_order"]) != trace["initial"]:
                raise ValueError("starting tour differs")
            item[name] = {str(t): evaluate(model, trace, t, search=search) for t in SECONDS}
            lengths = [block["accepted"] for block in item[name].values()]
            if lengths != sorted(lengths, reverse=True):
                raise ArithmeticError("penalized prefixes must be nested")
        output.append(item)
    return output


def statistics(rows):
    tests = {}
    summary = {}
    for seconds in SECONDS:
        key = str(seconds)
        block = summary[key] = {"seconds": seconds}
        costs = {}
        for name in METHODS:
            block[name] = {}
            for field in ("initial_J", "final_J", "initial_heads", "final_heads", "accepted"):
                values = np.array([[r[name][key][field] for r in group] for group in rows])
                costs[name, field] = values
                block[name][field] = {
                    "mean": float(values.mean()),
                    "sd_seed_means": float(values.mean(axis=1).std(ddof=1)),
                }
        gaps = {
            phase: costs["aero", phase + "_J"] - costs["grid", phase + "_J"]
            for phase in ("initial", "final")
        }
        gaps["change"] = gaps["final"] - gaps["initial"]
        start = gaps["initial"].mean()
        block["gap_reduction_pct"] = (
            float(-100 * gaps["change"].mean() / start) if start > 0 else None
        )
        if seconds == 0:
            zero = gaps["change"]
        else:
            gaps["interaction"] = gaps["change"] - zero
            for label, diff in gaps.items():
                tests[key + "s_" + label] = contrast(diff)
    return summary, adjust_family(tests)


def measure(*, search, workers=1):
    raw = SOURCE.read_bytes()
    doc = json.loads(raw)
    source = doc["by_seed_and_instance"]
    if (
        (doc["seeds"], doc["n"], doc["first_instance"], doc["instances"], doc["proposals"])
        != (SEEDS, N, FIRST, INSTANCES, K)
        or len(source) != len(SEEDS)
        or any(len(group) != INSTANCES for group in source)
        or doc["tolerance_J"] != TOL
    ):
        raise ValueError("unexpected insertion inputs")
    jobs = [(i, rows, search) for i, rows in enumerate(zip(*source, strict=True))]
    if workers == 1:
        layouts = []
        for i, job in enumerate(jobs, 1):
            layouts.append(layout(job))
            if search:
                print(f"{i}/{INSTANCES} deployments verified", flush=True)
    else:
        with ProcessPoolExecutor(workers) as pool:
            layouts = []
            for i, observations in enumerate(pool.map(layout, jobs), 1):
                layouts.append(observations)
                print(f"{i}/{INSTANCES} deployments verified", flush=True)
    rows = [list(group) for group in zip(*layouts, strict=True)]
    summary, tests = statistics(rows)
    if SOURCE.read_bytes() != raw:
        raise ValueError("the insertion observations changed during this run")
    return {
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "seeds": SEEDS,
        "first_instance": FIRST,
        "n": N,
        "instances": INSTANCES,
        "proposals": K,
        "setup_seconds": list(SECONDS),
        "hover_W": EnvConfig().p_hover,
        "tolerance_J": TOL,
        "summary": summary,
        "tests": tests,
        "by_seed_and_instance": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--verify", action="store_true", help="repeat every search without writing")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    measured = measure(search=True, workers=args.workers)
    if args.verify:
        if measured != json.loads(OUT.read_text()):
            raise ValueError("setup delay measurements differ")
    else:
        atomic_json(OUT, measured)
    print("All delayed searches match the prefix predictions.", flush=True)


if __name__ == "__main__":
    main()
