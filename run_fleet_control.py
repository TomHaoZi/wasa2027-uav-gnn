"""Evaluate K-means with the same sector allocation, eight starts and full JPR as the neural fleet."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from baselines import kmeans_repair_tsp
from env import EnvConfig, UAVWSNEnv, make_instance
from experiment_cache import atomic_json
from jpr import refine_candidate
from realistic_env import partition_multi_uav
from run_wasa_v5 import SEEDS

OUT = Path(__file__).resolve().parent / "results" / "wasa_fleet_control.json"
K = 8
N_CASES = 30
CASES = [(n, m) for n in (200, 300) for m in (2, 3, 4)]
W = "weighted_energy_J"


def solve_sector(sector, env, i, u, seed, *, varied=False):
    from run_count_control import counts

    sizes = counts(len(sector.pos))[:K] if varied and len(sector.pos) > 1 else [None] * K
    bank = []
    for j, size in enumerate(sizes):
        start = 10 * i + u + 10 * N_CASES * (seed * K + j)
        order = kmeans_repair_tsp(sector, env.cfg, k=size, seed=start)
        bank.append(dict(env.evaluate(sector, order), order=order))
    best = min(bank, key=lambda r: r[W])
    refined = refine_candidate(sector, env, best["order"], best)["jpr_m"]
    if any(r["collection_ratio"] != 1 for r in [*bank, refined]) or refined[W] > best[W]:
        raise ValueError("fleet search lost coverage or increased cost")
    return {
        "sensors": len(sector.pos),
        "bits": float(sector.data.sum()),
        "first_J": bank[0][W],
        "first_s": bank[0]["completion_time_s"],
        "winner_J": best[W],
        "cost_J": refined[W],
        "time_s": refined["completion_time_s"],
        "heads": refined["n_ch"],
        "length_m": refined["route_length_m"],
        "node_J": refined["node_energy_J"],
    }


def job(task, *, varied=False):
    n, m, seed = task
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    examples = []
    for i in range(N_CASES):
        inst = make_instance(n, cfg, seed=10000 + n * 100 + i)
        sectors = partition_multi_uav(inst, m)
        subrows = [
            solve_sector(sub, env, i, u, seed, varied=varied) for u, sub in enumerate(sectors)
        ]
        if len(subrows) != m or sum(b["sensors"] for b in subrows) != n:
            raise ValueError("sector partition mismatch")
        np.testing.assert_allclose(sum(b["bits"] for b in subrows), inst.data.sum())
        examples.append(subrows)
    print(n, m, seed, flush=True)
    return examples


def collate(n, m, observations):
    """Check each per-sector measurement and derive the fleet metrics."""
    cfg = EnvConfig()

    def gather(key):
        v = np.asarray(
            [[[sector[key] for sector in layout] for layout in seed] for seed in observations]
        )
        if v.shape != (len(SEEDS), N_CASES, m) or np.any(~np.isfinite(v)) or np.any(v < 0):
            raise ValueError("sector measurements are incomplete")
        return v

    sizes = gather("sensors")
    bits = gather("bits")
    np.testing.assert_equal(sizes.sum(axis=-1), n)
    for x in (sizes, bits):
        np.testing.assert_equal(x, np.broadcast_to(x[0], x.shape))
    if np.any(gather("heads") > sizes) or np.any(gather("heads") == 0):
        raise ValueError("invalid cluster-head count")
    flight_time = gather("length_m") / cfg.speed
    hover = bits / cfg.a2g_rate_ref
    np.testing.assert_allclose(gather("time_s"), flight_time + hover, rtol=1e-11)
    cost = gather("cost_J")
    np.testing.assert_allclose(
        cost,
        cfg.p_fly * flight_time + cfg.p_hover * hover + cfg.w_wsn * gather("node_J"),
        rtol=1e-11,
    )
    if np.any(cost > gather("winner_J")) or np.any(gather("winner_J") > gather("first_J")):
        raise ValueError("inconsistent start or refinement selection")
    return {
        "cost_J": cost.sum(axis=-1),
        "makespan_s": gather("time_s").max(axis=-1),
        "first_cost_J": gather("first_J")[0].sum(axis=-1),
        "first_makespan_s": gather("first_s")[0].max(axis=-1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    tasks = [(n, m, s) for n, m in CASES for s in SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = dict(zip(tasks, pool.map(job, tasks), strict=True))
    raw = {f"{n}_{m}": [records[n, m, s] for s in SEEDS] for n, m in CASES}
    for n, m in CASES:
        collate(n, m, raw[f"{n}_{m}"])
    atomic_json(
        OUT,
        {
            "seeds": SEEDS,
            "proposals_per_sector": K,
            "topologies": N_CASES,
            "numpy": np.__version__,
            "by_case_seed_layout_sector": raw,
        },
    )


if __name__ == "__main__":
    main()
