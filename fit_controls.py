"""Seed network construction before fitting all three architectures.

See docs/refits.md. Only the additional GAT and Transformer state dictionaries
need new files when AeroGraph reproduces the all-mean factorial cell.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from audit_checkpoints import CPU, validation, validation_mean
from env import EnvConfig, UAVWSNEnv
from experiment_cache import atomic_json
from model import (
    AeroGraphPolicy,
    GATDRLPolicy,
    Seq2SeqPointerPolicy,
    collate_instances,
    evaluate_batch_costs,
)
from run_paired_ablation import TRAIN, WEIGHTS
from run_replication import METHODS, SEEDS
from train_utils import train_pointer_policy

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REFIT = RESULTS / "checkpoints_refit"
OUT = RESULTS / "wasa_refit_training.json"
A, G, S = METHODS
RATES = {A: TRAIN["lr"], G: 1e-3, S: 5e-4}
NETS = {A: AeroGraphPolicy, G: GATDRLPolicy, S: Seq2SeqPointerPolicy}


def tensor_digest(state):
    """Identify values independently of the container format of torch.save."""
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        x = tensor.detach().cpu().contiguous().numpy()
        digest.update(json.dumps([key, x.dtype.str, x.shape]).encode("utf-8"))
        digest.update(x.tobytes())
    return digest.hexdigest()


def create(name, seed):
    torch.manual_seed(seed)
    return NETS[name]()


def load_state(path):
    return torch.load(path, map_location=CPU, weights_only=True)


def path_for(name, seed, reused=False):
    if reused:
        if name != A:
            raise ValueError("only AeroGraph has an all-mean factorial checkpoint")
        return WEIGHTS / f"mean_seed{seed}.pt"
    return REFIT / f"{name}_seed{seed}.pt"


def checkpoint(name, row):
    return path_for(name, row["seed"], row["matches_all_mean"])


def selected(name, row):
    model = create(name, row["seed"])
    if tensor_digest(model.state_dict()) != row["initial_sha256"]:
        raise ValueError("mismatched initialization")
    state = load_state(checkpoint(name, row))
    if tensor_digest(state) != row["selected_sha256"]:
        raise ValueError("mismatched selected weights")
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def validate(policy, seed):
    cfg = EnvConfig()
    env = UAVWSNEnv(cfg)
    measured = {}
    for n, items in validation(seed, cfg).items():
        batch = collate_instances(items, cfg, CPU)
        tours = policy.rollout_batch(batch, cfg, greedy=True)[0]
        costs, rows = evaluate_batch_costs(items, tours, env)
        if len(rows) != len(items) or any(row["collection_ratio"] != 1 for row in rows):
            raise ValueError("missing or incomplete validation tour")
        measured[str(n)] = costs.tolist()
    return measured


def fit(name, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print("fitting", name, seed, flush=True)
    policy = create(name, seed)
    initial = tensor_digest(policy.state_dict())
    options = {**TRAIN, "lr": RATES[name]}
    policy, history = train_pointer_policy(policy, EnvConfig(), seed=seed, **options, verbose=False)
    state = policy.state_dict()
    signature = tensor_digest(state)
    same = name == A and tensor_digest(load_state(path_for(name, seed, True))) == signature
    if not same:
        path = path_for(name, seed)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            torch.save(state, tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    points = [{"step": x["step"], "cost_J": x["val_cost"]} for x in history]
    cost = validate(policy, seed)
    if validation_mean(cost) != history[-1]["best_val_cost"]:
        raise ValueError("selected model does not reproduce validation cost")
    print("selected", name, seed, validation_mean(cost), "all_mean", same, flush=True)
    return {
        "seed": seed,
        "initial_sha256": initial,
        "selected_sha256": signature,
        "matches_all_mean": same,
        "validation": points,
        "best_step": min(points, key=lambda x: x["cost_J"])["step"],
        "by_size_J": cost,
    }


def verify(data):
    """Reconstruct initialization, selection and all validation predictions."""
    torch.set_num_threads(1)
    if (
        data["seeds"] != SEEDS
        or data["recipe"] != TRAIN
        or data["learning_rates"] != RATES
        or set(data["policies"]) != set(METHODS)
    ):
        raise ValueError("wrong training configuration")
    steps = list(range(TRAIN["val_every"], TRAIN["num_steps"] + 1, TRAIN["val_every"]))
    reused = 0
    for name in METHODS:
        rows = data["policies"][name]
        if [r["seed"] for r in rows] != SEEDS:
            raise ValueError("missing or unordered seeds")
        for row in rows:
            scores = row["validation"]
            if [r["step"] for r in scores] != steps or any(
                not np.isfinite(r["cost_J"]) or r["cost_J"] <= 0 for r in scores
            ):
                raise ValueError("missing or invalid validation scores")
            winner = min(scores, key=lambda x: x["cost_J"])
            if winner["step"] != row["best_step"] or winner["cost_J"] != validation_mean(
                row["by_size_J"]
            ):
                raise ValueError("incorrect validation winner")
            if validate(selected(name, row), row["seed"]) != row["by_size_J"]:
                raise ValueError("validation predictions changed")
            same = (
                name == A
                and tensor_digest(load_state(path_for(name, row["seed"], True)))
                == row["selected_sha256"]
            )
            if same != row["matches_all_mean"]:
                raise ValueError("inconsistent factorial weight reuse")
            reused += int(same)
    return {
        "policies": len(METHODS) * len(SEEDS),
        "matches_all_mean": reused,
        "checkpoints_per_policy": len(steps),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true", help="refit the 15 policies from scratch")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.fit:
        REFIT.mkdir(parents=True, exist_ok=True)
        rows = {}
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = {pool.submit(fit, m, s): (m, s) for s in SEEDS for m in METHODS}
            for future in as_completed(jobs):
                rows[jobs[future]] = future.result()
        output = {
            "seeds": SEEDS,
            "recipe": TRAIN,
            "learning_rates": RATES,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "policies": {m: [rows[m, s] for s in SEEDS] for m in METHODS},
        }
        output["summary"] = verify(output)
        atomic_json(OUT, output, indent=2)
    else:
        output = json.loads(OUT.read_text())
        if verify(output) != output["summary"]:
            raise ValueError("training summary is stale")
    print(output["summary"])


if __name__ == "__main__":
    main()
