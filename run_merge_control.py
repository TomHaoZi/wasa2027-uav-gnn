"""Compare merge trials with reallocating all 24 of them to additional swaps."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from env import EnvConfig, UAVWSNEnv, make_instance
from experiment_cache import atomic_json
from jpr import refine_candidate, stratified_parallel_rollouts
from paired_stats import adjust_family, contrast
from run_wasa_v5 import SEEDS, _load_model

OUT = Path(__file__).resolve().parent / "results" / "wasa_merge_control.json"
LIMITS = {"full": (36, 24, 24), "extra_swap": (36, 0, 48)}
SUITES = {"uniform": 20000, "clustered": 40000}
W = "weighted_energy_J"


class CallCounter(UAVWSNEnv):
    """Each complete refinement makes two polish scores and one initial recheck."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.calls = 0

    def evaluate(self, inst, order, **kwargs):
        m = super().evaluate(inst, order, **kwargs)
        if m["collection_ratio"] != 1 or len(order) != m["n_ch"]:
            raise ValueError("invalid trial cover")
        self.calls += 1
        return m


def measure(task):
    layout, seed = task
    cfg = EnvConfig()
    env = CallCounter(cfg)
    torch.set_num_threads(1)
    model = _load_model("AeroGraph", seed, torch.device("cpu"))
    observations = []
    for i in range(50):
        inst = make_instance(100, cfg, seed=SUITES[layout] + i, layout=layout)
        proposals, _ = stratified_parallel_rollouts(
            model, inst, cfg, env, k=1, rng_seed=80000 + seed * 1000 + i
        )
        order, m = proposals[0]
        row = {"raw_J": m[W]}
        for mode, (p, merge, s) in LIMITS.items():
            env.calls = 0
            run = refine_candidate(
                inst, env, order, m, max_prune_evals=p, max_merge_evals=merge, max_swap_evals=s
            )
            if "polished_J" in row and run["two_opt_m"][W] != row["polished_J"]:
                raise ValueError("different starting tours")
            row["polished_J"] = run["two_opt_m"][W]
            row[mode + "_J"] = run["jpr_m"][W]
            row[mode + "_trials"] = env.calls - 3
            row[mode + "_heads"] = run["jpr_m"]["n_ch"]
        observations.append(row)
    print(layout, seed, flush=True)
    return observations


def summarize(raw):
    report, tests = {}, {}
    for layout in SUITES:
        rows = raw[layout]

        def get(key, rows=rows):
            x = np.array([[obs[key] for obs in seed] for seed in rows])
            if x.shape != (5, 50) or not np.isfinite(x).all():
                raise ValueError("invalid observation matrix")
            return x

        if np.any(get("polished_J") > get("raw_J")):
            raise ValueError("initial polish increased cost")
        summary = {}
        for mode, limits in LIMITS.items():
            n = get(mode + "_trials")
            if np.any(n < 0) or np.any(n > sum(limits)):
                raise ValueError("edit score limit exceeded")
            energy = get(mode + "_J")
            if np.any(energy > get("polished_J")) or np.any(energy <= 0):
                raise ValueError("invalid postprocessor score")
            summary[mode] = {
                "mean_J": float(energy.mean()),
                "std_J": float(energy.mean(axis=1).std(ddof=1)),
                "mean_trials": float(n.mean()),
                "max_trials": int(n.max()),
                "mean_heads": float(get(mode + "_heads").mean()),
            }
        tests[layout] = contrast(get("full_J") - get("extra_swap_J"))
        report[layout] = summary
    return report, adjust_family(tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(layout, s) for layout in SUITES for s in SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = dict(zip(jobs, pool.map(measure, jobs), strict=True))
    raw = {layout: [records[layout, s] for s in SEEDS] for layout in SUITES}
    summary, tests = summarize(raw)
    out = {
        "seeds": SEEDS,
        "instance_seed0": SUITES,
        "n": 100,
        "k": 1,
        "budgets_prune_merge_swap": LIMITS,
        "summary": summary,
        "full_minus_extra_swap": tests,
        "by_layout_seed_instance": raw,
    }
    atomic_json(OUT, out, indent=2)


if __name__ == "__main__":
    main()
