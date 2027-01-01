"""Matched single-proposal lifetime control and score ablation, 40 rounds per layout."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from baselines import run_baseline
from env import EnvConfig, UAVWSNEnv, make_instance
from jpr import refine_candidate, run_jpr_pipeline
from paired_stats import adjust_family, contrast
from run_wasa_v4_part2 import _sim_lifetime_one
from run_wasa_v5 import SEEDS, _load_model

OUT = Path(__file__).resolve().parent / "results" / "wasa_lifetime_control.json"
VARIANTS = ("aero", "km", "aero_raw_score")
ENDPOINTS = ("fnd", "tnd10", "tnd25", "alive_r20", "low_bat_ch_rate_pct")


class RawCost(UAVWSNEnv):
    """Remove 1/b_i only from the acceptance objective, preserving policy inputs and trial ranks."""

    def evaluate(self, inst, order, **kwargs):
        m = super().evaluate(inst, order, **kwargs)
        m["weighted_energy_J"] = m["uav_energy_J"] + self.cfg.w_wsn * m["raw_wsn_energy_J"]
        return m


def simulate(task):
    seed, i = task
    torch.set_num_threads(1)
    cfg = EnvConfig(node_energy=50.0)
    base = make_instance(100, cfg, seed=50000 + i)
    policy = _load_model("AeroGraph", seed, torch.device("cpu"))
    rows = {}
    for method in VARIANTS:
        env = RawCost(cfg) if method == "aero_raw_score" else UAVWSNEnv(cfg)

        def planner(current, r, method=method, env=env):
            key = seed * 10000 + i * 100 + r
            if method == "km":
                proposal = run_baseline("kmeans_repair_tsp", current, env, seed=key)
                result = refine_candidate(current, env, proposal["order"], proposal)
            else:
                result = run_jpr_pipeline(policy, current, cfg, env, k=1, rng_seed=key)
            return result["jpr_order"]

        rows[method] = _sim_lifetime_one(
            method, base, cfg, env, policy, torch.device("cpu"), topo_idx=i, planner=planner
        )
    print(seed, i, flush=True)
    return rows


def summarize(raw):
    reports = {}
    arrays = {}
    for name in VARIANTS:
        rows = raw[name]
        endpoints = {k: np.asarray([[r[k] for r in seed] for seed in rows]) for k in ENDPOINTS}
        curves = np.array([[r["alive_curve"] for r in seed] for seed in rows])
        if curves.shape != (5, 20, 40) or np.any(np.diff(curves, axis=-1) > 0):
            raise ValueError("unexpected survival trace")
        for key, threshold in zip(ENDPOINTS[:3], (99, 90, 75)):
            reached = curves <= threshold
            np.testing.assert_array_equal(
                endpoints[key], np.where(reached.any(-1), reached.argmax(-1) + 1, 41)
            )
        np.testing.assert_array_equal(endpoints["alive_r20"], curves[:, :, 19])
        endpoints["alive_r30"] = curves[:, :, 29]
        arrays[name] = endpoints
        summary = {"alive_curve": curves.mean(axis=(0, 1)).tolist()}
        for key, x in endpoints.items():
            summary[key] = float(x.mean())
            summary[key + "_std"] = float(x.mean(axis=1).std(ddof=1))
        reports[name] = summary
    tests = {
        name + "_" + k: contrast(arrays["aero"][k] - arrays[name][k])
        for name in VARIANTS[1:]
        for k in ENDPOINTS
    }
    return reports, adjust_family(tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks = [(s, i) for s in SEEDS for i in range(20)]
    with ProcessPoolExecutor(args.workers) as pool:
        records = dict(zip(tasks, pool.map(simulate, tasks), strict=True))
    raw = {m: [[records[s, i][m] for i in range(20)] for s in SEEDS] for m in VARIANTS}
    summary, tests = summarize(raw)
    result = {
        "seeds": SEEDS,
        "instance_seed0": 50000,
        "topologies": 20,
        "rounds": 40,
        "proposals": 1,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "summary": summary,
        "aero_minus": tests,
        "by_seed_and_instance": raw,
    }
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
