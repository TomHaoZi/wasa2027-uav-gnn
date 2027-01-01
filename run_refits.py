"""Evaluate networks with explicitly seeded initialization. See docs/refits.md."""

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
from fit_controls import A, G, S, METHODS, SEEDS, checkpoint, selected
from insertion import InsertionCosts, W
from jpr import run_jpr_pipeline
from run_heldout import DISJOINT, N as SMALL
from run_insertion import FIRST, N as LARGE, verify as verify_insertions
from run_search_control import INSTANCES, K

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "build" / "refits"
OUT = ROOT / "results" / "wasa_refits.json"
CASES = {
    **{k: (SMALL, k, start) for k, start in DISJOINT.items()},
    "insertion": (LARGE, "uniform", FIRST),
}


def load(name):
    return json.loads((ROOT / "results" / ("wasa_" + name + ".json")).read_text())


def shard(job):
    return CACHE / ("_".join(map(str, job)) + ".json")


def design(case, seed, i):
    n, layout, first = CASES[case]
    index = first + i
    offset = 2000000 if case == "insertion" else 1000000
    return n, layout, index, offset + index + 1000 * seed


@lru_cache(None)
def model_for(name, seed):
    return selected(name, load("refit_training")["policies"][name][seed])


def run(job):
    case, name, seed, i = job
    torch.set_num_threads(1)
    n, layout, index, rng = design(case, seed, i)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    inst = make_instance(n, cfg, seed=index, layout=layout)
    result = run_jpr_pipeline(model_for(name, seed), inst, cfg, env, k=K, rng_seed=rng)
    saved = {"seed": seed, "layout_seed": index, "sampling_seed": rng}
    for key in ("raw", "jpr"):
        saved[key + "_order"] = list(map(int, result[key + "_order"]))
        saved[key + "_J"] = result[key + "_m"][W]
    if case == "insertion":
        saved["insertion"] = InsertionCosts(inst, env).descend(saved["jpr_order"])
    atomic_json(shard(job), saved)
    return shard(job).stem


def verify_route(env, inst, row, phase):
    order = row[phase + "_order"]
    if (
        not order
        or len(set(order)) != len(order)
        or any(
            type(i) is not int or not 0 <= i < len(inst.alive) or not inst.alive[i] for i in order
        )
    ):
        raise ValueError("invalid ordered cover")
    metrics = env.evaluate(inst, order)
    if metrics["collection_ratio"] != 1 or metrics[W] != row[phase + "_J"]:
        raise ValueError("refit result failed independent rescoring")
    return metrics[W]


def measurements(case, methods, comparison, full):
    env = UAVWSNEnv(EnvConfig())
    if set(methods) != set(METHODS):
        raise ValueError("incomplete set of policies")
    for rows in methods.values():
        if len(rows) != len(SEEDS) or any(len(r) != INSTANCES for r in rows):
            raise ValueError("incomplete refit results")
    large = case == "insertion"
    rivals = ("original", "grid") if large else ("original", "grid", "fixed")
    scores = {
        phase: {name: np.empty((len(SEEDS), INSTANCES)) for name in (*METHODS, *rivals)}
        for phase in (("initial", "final") if large else ("initial",))
    }
    for i in range(INSTANCES):
        n, layout, index, _ = design(case, 0, i)
        inst = make_instance(n, env.cfg, seed=index, layout=layout)
        insert = InsertionCosts(inst, env) if large else None
        for seed in SEEDS:
            rng = design(case, seed, i)[3]
            ref = comparison[seed][i]
            if ref["instance" if large else "layout_seed"] != index:
                raise ValueError("inconsistent reference layout")
            for name in rivals:
                peer = ref["aero" if name == "original" else name]
                for phase in scores:
                    scores[phase][name][seed, i] = peer[phase][W] if large else peer["cost_J"]
            for name, rows in methods.items():
                row = rows[seed][i]
                if (row["seed"], row["layout_seed"], row["sampling_seed"]) != (seed, index, rng):
                    raise ValueError("inconsistent layout or rollout stream")
                raw = verify_route(env, inst, row, "raw")
                refined = verify_route(env, inst, row, "jpr")
                if refined > raw:
                    raise ValueError("refinement raised the cost")
                scores["initial"][name][seed, i] = refined
                if large:
                    trace = row["insertion"]
                    if trace["initial_order"] != row["jpr_order"] or trace["initial"][W] != refined:
                        raise ValueError("insertion and JPR endpoints do not match")
                    verify_insertions(insert, trace, full=full)
                    scores["final"][name][seed, i] = trace["final"][W]
    return scores


def comparisons(data):
    from paired_stats import adjust_family, contrast

    small, large, gaps = {}, {}, {}
    for layout in DISJOINT:
        rows = data[layout]["initial"]
        for ref in (G, S, "original", "fixed", "grid"):
            gaps[layout, ref] = rows[A] - rows[ref]
            small[layout + "_" + ref] = contrast(gaps[layout, ref])
    for ref in ("fixed", "grid"):
        small["interaction_" + ref] = contrast(gaps["clustered", ref] - gaps["uniform", ref])

    for phase, rows in data["insertion"].items():
        for ref in (G, S, "original"):
            large[A + "_vs_" + ref + "_" + phase] = contrast(rows[A] - rows[ref])
        for name in METHODS:
            gaps[phase, name] = rows[name] - rows["grid"]
            large[name + "_vs_grid_" + phase] = contrast(gaps[phase, name])
    for name in METHODS:
        large[name + "_vs_grid_change"] = contrast(gaps["final", name] - gaps["initial", name])
    return {"refit100": adjust_family(small), "refit500": adjust_family(large)}


def summarize(rows, references, training, *, full=False):
    if set(rows) != set(CASES):
        raise ValueError("unexpected refit cohorts")
    arrays = {
        case: measurements(case, methods, references[case], full) for case, methods in rows.items()
    }
    means = {
        case: {
            phase: {
                name: {"mean_J": float(x.mean()), "sd_J": float(x.mean(1).std(ddof=1))}
                for name, x in group.items()
            }
            for phase, group in phases.items()
        }
        for case, phases in arrays.items()
    }
    tests = comparisons(arrays)
    for method in METHODS:
        start = tests["refit500"][method + "_vs_grid_initial"]["mean"]
        end = tests["refit500"][method + "_vs_grid_final"]["mean"]
        means["insertion"].setdefault("gap_change", {})[method] = {
            "reduction_pct": 100 * (1 - end / start) if start > 0 else None,
            "edits": sum(
                len(row["insertion"]["edits"])
                for group in rows["insertion"][method]
                for row in group
            ),
        }
    return {
        "seeds": SEEDS,
        "proposals": K,
        "instances_per_case": INSTANCES,
        "selected_tensors": {
            m: [r["selected_sha256"] for r in training["policies"][m]] for m in METHODS
        },
        "summary": means,
        "tests": tests,
        "by_case_method_seed_layout": rows,
    }


def references():
    return {
        **load("disjoint")["by_seed_and_instance"],
        "insertion": load("insertion")["by_seed_and_instance"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="reuse verified cache inputs")
    parser.add_argument("--verify", action="store_true", help="replay every insertion decision")
    args = parser.parse_args()
    training = load("refit_training")
    if args.verify:
        doc = json.loads(OUT.read_text())
        if summarize(doc["by_case_method_seed_layout"], references(), training, full=True) != doc:
            raise ValueError("refit verification failed")
        print("All refit tours and insertion decisions reproduced.")
        return
    files = [
        "run_refits.py",
        "fit_controls.py",
        "run_insertion.py",
        "insertion.py",
        "run_heldout.py",
        "run_count_control.py",
        "docs/refits.md",
        "results/wasa_refit_training.json",
        "results/wasa_disjoint.json",
        "results/wasa_insertion.json",
    ]
    for name in METHODS:
        files.extend(str(checkpoint(name, r).relative_to(ROOT)) for r in training["policies"][name])
    inputs = fingerprint(files, [], SEEDS, args.workers)
    jobs = [
        (case, m, s, i) for i in range(INSTANCES) for s in SEEDS for case in CASES for m in METHODS
    ]
    mask = prepare(CACHE, [shard(j) for j in jobs], inputs, args.resume)
    pending = [j for j, needed in zip(jobs, mask, strict=True) if needed]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, j) for j in pending]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"{i}/{len(futures)} {future.result()}", flush=True)
    rows = {
        case: {
            m: [
                [json.loads(shard((case, m, s, i)).read_text()) for i in range(INSTANCES)]
                for s in SEEDS
            ]
            for m in METHODS
        }
        for case in CASES
    }
    atomic_json(OUT, summarize(rows, references(), training))
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
