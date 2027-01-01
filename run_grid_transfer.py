"""Evaluate the same cluster-count grid under shifts, joint disk routing and sector planning.

All neural observations and environmental draws come from the matched studies.
The first classical proposal of a restart block has the original count. We
check its score before interpreting any of the new comparisons.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from baselines import kmeans_repair_tsp
from disk_routes import TangentRouteEnv
from env import EnvConfig, UAVWSNEnv, make_instance
from experiment_cache import atomic_json, fingerprint, prepare
from paired_stats import adjust_family, contrast
from realistic_env import RealisticChannelNFZConfig, make_nfz_and_channel
from run_count_control import counts
import run_fleet_control as fleet
from run_search_control import K, INSTANCES, SEEDS
from run_shifts import WEIGHTS, SENSITIVITY, score_bank

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "build" / "grid_transfer"
OUT = ROOT / "results" / "wasa_grid_transfer.json"
CONDITIONS = (*SENSITIVITY, "pre", "wind", "burst", "urban")


def proposals(inst, cfg, seed, i):
    return [
        kmeans_repair_tsp(inst, cfg, k=k, seed=i + INSTANCES * (seed * K + j))
        for j, k in enumerate(counts(int(inst.alive.sum())))
    ]


def scene(i):
    cfg, rcfg = EnvConfig(), RealisticChannelNFZConfig()
    env = UAVWSNEnv(cfg)
    inst = make_instance(100, cfg, seed=60000 + i)
    base = make_instance(100, cfg, seed=20000 + i)
    channel = make_nfz_and_channel(base, cfg, rcfg, seed=50000 + i)
    joint = TangentRouteEnv(cfg, rcfg, channel, base.depot)
    failed = make_instance(100, cfg, seed=20200 + i, fail_ratio=0.2)
    rng = np.random.default_rng(68000)
    for _ in range(i + 1):
        bits = np.where(
            rng.random(100) < 0.2, rng.uniform(4.5e6, 6e6, 100), rng.uniform(0.5e6, 1.5e6, 100)
        )
    burst = replace(base, data=bits)
    angle = np.random.default_rng(66000).uniform(0, 2 * np.pi, INSTANCES)[i]
    wind = 8 * np.array([np.cos(angle), np.sin(angle)])
    rows = []
    for seed in SEEDS:
        row = {}
        for radius in (180, 220, 260):
            radio = UAVWSNEnv(replace(cfg, g2g_range=float(radius)))
            orders = proposals(inst, radio.cfg, seed, i)
            bank = {"grid": (orders[0], orders)}
            if radius == 220:
                for label, weight in WEIGHTS.items():
                    row[label] = score_bank(
                        inst, UAVWSNEnv(replace(cfg, w_wsn=float(weight))), bank
                    )
            else:
                row["R" + str(radius)] = score_bank(inst, radio, bank)
        # The classical constructor uses positions, battery state and radius.
        # Only the score sees wind, burst payloads and urban link conditions.
        for layout, cases in (
            (failed, (("pre", failed, env, None),)),
            (
                base,
                (
                    ("wind", base, env, wind),
                    ("burst", burst, env, None),
                    ("urban", base, joint, None),
                ),
            ),
        ):
            orders = proposals(layout, cfg, seed, i)
            for key, current, sim, velocity in cases:
                row[key] = score_bank(current, sim, {"grid": (orders[0], orders)}, velocity)
        rows.append(row)
    return rows


def file_for(task):
    return CACHE / ("_".join(map(str, task)) + ".json")


def evaluate(task):
    torch.set_num_threads(1)
    data = scene(task[1]) if task[0] == "scene" else fleet.job(task[1:], varied=True)
    output = file_for(task)
    atomic_json(output, data)
    return output.stem


def summarize(data, shifts, urban):
    comparisons, summary = {}, {}
    for condition in CONDITIONS:
        raw = {key: np.asarray(x) for key, x in data[condition].items()}
        if any(
            x.shape != (5, 50) or not np.isfinite(x).all() or np.any(x <= 0) for x in raw.values()
        ):
            raise ValueError("invalid grid results")
        if condition == "urban":
            aero = np.asarray(urban["aero_joint_J"])
            np.testing.assert_allclose(raw["grid_single_J"], urban["km_joint_J"], rtol=1e-11)
        else:
            aero = np.asarray(shifts[condition]["aero_full_J"])
            np.testing.assert_allclose(
                raw["grid_single_J"], shifts[condition]["km_single_J"], rtol=1e-11
            )
        score = raw["grid_full_J"]
        weight = WEIGHTS.get(condition, EnvConfig().w_wsn)
        np.testing.assert_allclose(
            score, raw["grid_uav_J"] + weight * raw["grid_node_J"], rtol=1e-11
        )
        if condition != "wind" and np.any(score > raw["grid_single_J"]):
            raise ValueError("final score exceeds first proposal")
        summary[condition] = {
            "mean_J": float(score.mean()),
            "sd_J": float(score.mean(axis=1).std(ddof=1)),
            "aero_saving_pct": float(100 * (1 - aero.mean() / score.mean())),
            "heads": float(raw["grid_heads"].mean()),
        }
        comparisons[condition] = contrast(aero - score)
    return summary, adjust_family(comparisons)


def load_results(stem):
    return json.loads((ROOT / "results" / ("wasa_" + stem + ".json")).read_text())


def collect():
    scenes = [json.loads(file_for(("scene", i)).read_text()) for i in range(INSTANCES)]
    data = {
        condition: {
            key: [[layout[s][condition][key] for layout in scenes] for s in SEEDS]
            for key in scenes[0][0][condition]
        }
        for condition in CONDITIONS
    }
    summary, tests = summarize(
        data,
        load_results("shifts")["by_seed_and_instance"],
        load_results("urban_validation")["by_seed_and_instance"],
    )
    sectors = {}
    previous = load_results("fleet_control")["by_case_seed_layout_sector"]
    for n, m in fleet.CASES:
        label = f"{n}_{m}"
        sectors[label] = [json.loads(file_for(("fleet", n, m, s)).read_text()) for s in SEEDS]
        fleet.collate(n, m, sectors[label])
        for key in ("first_J", "first_s", "sensors", "bits"):

            def values(rows, key=key):
                return [[[r[key] for r in layout] for layout in seed] for seed in rows]

            np.testing.assert_allclose(values(sectors[label]), values(previous[label]), rtol=1e-11)
    return {
        "seeds": SEEDS,
        "proposals": K,
        "topologies": INSTANCES,
        "summary": summary,
        "tests": tests,
        "by_seed_and_instance": data,
        "fleet": {
            "seeds": SEEDS,
            "proposals_per_sector": fleet.K,
            "topologies": fleet.N_CASES,
            "by_case_seed_layout_sector": sectors,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks = [("scene", i) for i in range(INSTANCES)] + [
        ("fleet", n, m, s) for n, m in fleet.CASES for s in SEEDS
    ]
    inputs = fingerprint(
        [
            "run_grid_transfer.py",
            "run_fleet_control.py",
            "run_count_control.py",
            "run_shifts.py",
            "disk_routes.py",
            "run_wasa_v4_part2.py",
            "run_wasa_v4_part1.py",
        ],
        [],
        SEEDS,
        args.workers,
    )
    mask = prepare(CACHE, [file_for(t) for t in tasks], inputs, args.resume)
    pending = [t for t, need in zip(tasks, mask, strict=True) if need]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(evaluate, t) for t in pending]
        for j, job in enumerate(as_completed(jobs), 1):
            print(f"{j}/{len(jobs)} {job.result()}", flush=True)
    atomic_json(OUT, collect())
    print(OUT, flush=True)


if __name__ == "__main__":
    main()
