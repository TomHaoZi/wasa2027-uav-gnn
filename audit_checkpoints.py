"""Re-evaluate the archived models on the exact validation streams used for selection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from env import EnvConfig, UAVWSNEnv, make_instance
from model import AeroGraphPolicy, collate_instances, evaluate_batch_costs
from run_paired_ablation import POOLS, TRAIN, WEIGHTS
from run_wasa_v5 import SEEDS, _load_model

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "wasa_validation.json"
CPU = torch.device("cpu")
PRIMARY = ("AeroGraph", "Seq2Seq-RL", "GAT-DRL")
FACTORIAL = tuple(mode for modes, _ in POOLS.values() for mode in modes)


def archived_values():
    prior = json.loads((RESULTS / "summary.json").read_text())["train_info"]["pointer"]
    update = json.loads((RESULTS / "train_v4_log.json").read_text())["jobs"]
    source = [row for rows in prior.values() for row in rows]
    return {
        (item["name"], item["seed"]): item["best_val"]
        for item in source + update
        if item["name"] in PRIMARY and not item.get("skipped")
    }


def validation(seed, cfg):
    """Match the original nested generator order, including the first augmented case."""
    rng = np.random.default_rng(9000 + seed)
    return {
        n: [
            make_instance(
                n,
                cfg,
                seed=int(rng.integers(0, 10_000_000)),
                layout="clustered" if k % 3 == 0 else "uniform",
                fail_ratio=0.1 if k % 4 == 0 else 0.0,
            )
            for k in range(16)
        ]
        for n in TRAIN["n_choices"]
    }


def load(name, seed):
    if name in PRIMARY:
        return _load_model(name, seed, CPU)
    policy = AeroGraphPolicy(agg=name)
    policy.load_state_dict(
        torch.load(WEIGHTS / f"{name}_seed{seed}.pt", map_location=CPU, weights_only=True)
    )
    return policy.eval()


def validation_mean(data):
    # Reproduce the two successive float32 reductions used in train_utils.
    by_size = np.asarray([data[str(n)] for n in TRAIN["n_choices"]], dtype=np.float32)
    if by_size.shape != (3, 16) or np.any(~np.isfinite(by_size)) or np.any(by_size <= 0):
        raise ValueError("invalid validation set")
    return float(np.mean(by_size.mean(axis=1)))


@torch.no_grad()
def measure(names):
    torch.set_num_threads(1)
    archived = archived_values()
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    observations = {name: [] for name in names}
    for seed in SEEDS:
        stream = validation(seed, cfg)
        batches = {n: collate_instances(items, cfg, CPU) for n, items in stream.items()}
        for name in names:
            net = load(name, seed)
            data = {}
            for n, instances in stream.items():
                tours = net.rollout_batch(batches[n], cfg, greedy=True)[0]
                values, metrics = evaluate_batch_costs(instances, tours, env)
                if any(row["collection_ratio"] != 1 for row in metrics):
                    raise ValueError("incomplete greedy validation tour")
                data[str(n)] = values.tolist()
            value = validation_mean(data)
            row = {"seed": seed, "cost_J": data, "validation_J": value}
            if name in PRIMARY:
                ref = archived[name, seed]
                row.update(archived_J=ref, change_J=value - ref)
            observations[name].append(row)
            print(name, seed, value, row.get("change_J", ""), flush=True)
    return observations


def check(rows):
    if set(rows) != set(PRIMARY + FACTORIAL):
        raise ValueError("missing validation policies")
    archived = archived_values()
    diff = []
    for name, group in rows.items():
        if [row["seed"] for row in group] != SEEDS:
            raise ValueError("missing validation seeds")
        for item in group:
            value = validation_mean(item["cost_J"])
            if value != item["validation_J"]:
                raise ValueError("validation averages disagree")
            if name in PRIMARY:
                ref = archived[name, item["seed"]]
                if item["archived_J"] != ref or item["change_J"] != value - ref:
                    raise ValueError("checkpoint comparison is stale")
                diff.append(value - ref)
    return {
        "archived": len(diff),
        "same_float32_mean": diff.count(0.0),
        "max_abs_change_J": max(map(abs, diff)),
        "evaluated": sum(map(len, rows.values())),
    }


if __name__ == "__main__":
    rows = measure(PRIMARY + FACTORIAL)
    output = {"summary": check(rows), "n_per_size": 16, "seeds": SEEDS, "by_model": rows}
    OUT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
