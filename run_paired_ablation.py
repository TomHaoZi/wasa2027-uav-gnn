"""Factorial retraining. Vary local messages, UAV context and pointer pooling independently."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from env import EnvConfig, UAVWSNEnv, make_test_suite
from model import AeroGraphPolicy, collate_instances
from run_wasa_v5 import SEEDS, paired_wilcoxon
from train_utils import train_pointer_policy

ROOT = Path(__file__).resolve().parent / "results"
WEIGHTS = ROOT / "checkpoints_paired"
POOLS = {
    "mean": (("mean", "g2g_sum"), "wasa_ablation.json"),
    "sum": (("context_sum", "sum"), "wasa_context_ablation.json"),
    "uav": (("uav_sum", "g2g_uav_sum"), "wasa_uav_ablation.json"),
    "pointer": (("pointer_sum", "g2g_pointer_sum"), "wasa_pointer_ablation.json"),
}
SCALES = (50, 100, 200, 300)
COUNT = 50
TRAIN = {
    "num_steps": 450,
    "batch_size": 32,
    "lr": 1.5e-3,
    "n_choices": [30, 40, 50],
    "use_aug": True,
    "val_every": 50,
}


def evaluate(job):
    mode, seed, retrain = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)  # before initialization, identical weights in each pair
    torch.use_deterministic_algorithms(True)
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    policy = AeroGraphPolicy(agg=mode)
    path = WEIGHTS / f"{mode}_seed{seed}.pt"
    if retrain:
        print("training", mode, seed, flush=True)
        policy, _ = train_pointer_policy(policy, cfg, seed=seed, **TRAIN, verbose=False)
        torch.save(policy.state_dict(), path)
    else:
        policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    policy.eval()
    out = {}
    with torch.no_grad():
        for n in SCALES:
            suite = make_test_suite(n, cfg, num_instances=COUNT, seed0=10000 + n * 100)
            batch = collate_instances(suite, cfg, torch.device("cpu"))
            tours, _, _ = policy.rollout_batch(batch, cfg, greedy=True)
            metrics = [env.evaluate(inst, tour) for inst, tour in zip(suite, tours, strict=True)]
            if any(row["collection_ratio"] != 1 for row in metrics):
                raise ValueError("incomplete coverage")
            out[n] = [row["weighted_energy_J"] for row in metrics]
    print(mode, seed, [round(float(np.mean(row)), 1) for row in out.values()], flush=True)
    return (mode, seed), out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true", help="replace all ten paired checkpoints")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--pooling",
        choices=POOLS,
        default="mean",
        help="global sum pooling at neither (mean), both (sum), or only the named site",
    )
    args = parser.parse_args()
    modes, output = POOLS[args.pooling]
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    jobs = [(mode, seed, args.retrain) for seed in SEEDS for mode in modes]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = dict(pool.map(evaluate, jobs))
    result = {
        "seeds": SEEDS,
        "train": TRAIN,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "instance_count": COUNT,
        "uniform": {},
    }
    for n in SCALES:
        block = {"instance_seed0": 10000 + n * 100}
        means = {}
        for mode in modes:
            x = np.asarray([rows[mode, seed][n] for seed in SEEDS])
            means[mode] = x.mean(axis=0)
            block[mode] = {
                "weighted_energy_J": float(x.mean()),
                "weighted_energy_J_std": float(x.mean(axis=1).std(ddof=1)),
                "by_seed_and_instance_J": x.tolist(),
            }
        block["mean_vs_sum"] = paired_wilcoxon(means[modes[0]], means[modes[1]])
        block["sum_increase_pct"] = float(100 * (means[modes[1]].mean() / means[modes[0]].mean() - 1))
        result["uniform"][str(n)] = block
    (ROOT / output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
