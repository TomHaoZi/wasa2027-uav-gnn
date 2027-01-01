"""Check the urban cost proxy against a joint tangent graph on the same 50 scenes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from baselines import run_baseline
from disk_routes import TangentRouteEnv
from env import EnvConfig, make_instance
from experiment_cache import atomic_json
from jpr import refine_candidate, stratified_parallel_rollouts
from realistic_env import (
    RealisticChannelNFZConfig,
    RealisticUAVWSNEnv,
    make_nfz_and_channel,
)
from run_search_control import INSTANCES, K, kmeans_search
from run_wasa_v5 import SEEDS, _load_model, paired_wilcoxon

OUT = Path(__file__).resolve().parent / "results" / "wasa_urban_validation.json"


def check_scene(i):
    torch.set_num_threads(1)
    cfg, rcfg = EnvConfig(), RealisticChannelNFZConfig()
    inst = make_instance(100, cfg, seed=20000 + i)
    scene = make_nfz_and_channel(inst, cfg, rcfg, seed=50000 + i)
    if len(scene["nfz_centers"]) != rcfg.n_nfz:
        raise ValueError("missing obstacle")
    proxy = RealisticUAVWSNEnv(cfg, rcfg, scene)
    joint = TangentRouteEnv(cfg, rcfg, scene, inst.depot)
    rows, orders = [], []
    for seed in SEEDS:
        key = i + INSTANCES * K * seed
        baseline = run_baseline("kmeans_repair_tsp", inst, joint, seed=key)
        archive = proxy.evaluate(inst, baseline["order"])
        model = _load_model("AeroGraph", seed, torch.device("cpu"))
        # Scene-independent policy. Use exactly the same rollouts under both metrics.
        proposals, _ = stratified_parallel_rollouts(
            model, inst, cfg, proxy, k=K, rng_seed=90000 + seed * 1000 + i
        )
        old = refine_candidate(inst, proxy, *proposals[0])
        tours = [(o, joint.evaluate(inst, o)) for o, _ in proposals]
        winner = min(tours, key=lambda x: x[1]["weighted_energy_J"])
        new = refine_candidate(inst, joint, *winner)
        km = kmeans_search(inst, joint, seed, i)
        rescued = joint.evaluate(inst, old["jpr_order"])
        metrics = [baseline, archive, rescued, new["jpr_m"], old["jpr_m"], km["jpr_m"]]
        if any(m["collection_ratio"] != 1 for m in metrics):
            raise AssertionError("incomplete urban cover")
        orders.append(
            {
                "aero_proxy": list(map(int, old["jpr_order"])),
                "aero_joint": list(map(int, new["jpr_order"])),
                "km": list(map(int, baseline["order"])),
                "km16_joint": list(map(int, km["jpr_order"])),
            }
        )
        rows.append(
            {
                "aero_proxy_J": old["jpr_m"]["weighted_energy_J"],
                "aero_rescored_J": rescued["weighted_energy_J"],
                "aero_joint_J": new["jpr_m"]["weighted_energy_J"],
                "aero_detour_m": new["jpr_m"]["detour_m"],
                "aero_delta_m": rescued["route_length_m"] - old["jpr_m"]["route_length_m"],
                "km_proxy_J": archive["weighted_energy_J"],
                "km_joint_J": baseline["weighted_energy_J"],
                "km_detour_m": baseline["detour_m"],
                "km16_joint_J": km["jpr_m"]["weighted_energy_J"],
            }
        )
    print("scene", i, flush=True)
    return rows, orders


def summarize(raw):
    out = {}
    for key, matrix in raw.items():
        x = np.array(matrix)
        out[key] = float(x.mean())
        out[key + "_std"] = float(x.mean(axis=1).std(ddof=1))
    delta = np.abs(raw["aero_delta_m"])
    out["largest_abs_change_m"] = float(delta.max())
    out["mean_abs_change_m"] = float(delta.mean())
    out["routes_changed_over_1cm"] = int((delta > 0.01).sum())
    out["route_count"] = int(delta.size)
    tests = {}
    for key in ("km_joint_J", "km16_joint_J"):
        tests[key] = paired_wilcoxon(np.mean(raw["aero_joint_J"], axis=0), np.mean(raw[key], axis=0))
    return out, tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows, orders = zip(*pool.map(check_scene, range(INSTANCES)), strict=True)
    raw = {key: [[scene[s][key] for scene in rows] for s in SEEDS] for key in rows[0][0]}
    summary, tests = summarize(raw)
    out = {
        "seeds": SEEDS,
        "instance_seed0": 20000,
        "scene_seed0": 50000,
        "instances": INSTANCES,
        "proposals": K,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "summary": summary,
        "aero_vs": tests,
        "by_seed_and_instance": raw,
        "orders_by_seed_and_instance": [[scene[s] for scene in orders] for s in SEEDS],
    }
    atomic_json(OUT, out)


if __name__ == "__main__":
    main()
