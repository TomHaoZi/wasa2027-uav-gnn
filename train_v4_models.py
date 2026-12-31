"""Train missing 5-seed checkpoints (AeroGraph s3-4, Seq2Seq-RL s3-4, Abl_wo_Aug s3-4)
and the new 2024-style 5-seed GAT-DRL baseline (s0-4) in parallel across CPU cores."""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch

from env import EnvConfig
from model import AeroGraphPolicy, GATDRLPolicy, Seq2SeqPointerPolicy
from train_utils import train_pointer_policy

ROOT = "/workspace/wasa2027-uav-gnn"
CKPT_DIR = os.path.join(ROOT, "results", "checkpoints_v3")
os.makedirs(CKPT_DIR, exist_ok=True)

STEPS_MAIN = 450
STEPS_ABL = 400


def _train_job(job: dict) -> dict:
    torch.set_num_threads(2)
    name = job["name"]
    seed = job["seed"]
    ckpt_path = os.path.join(CKPT_DIR, f"{name}_seed{seed}.pt")
    if os.path.exists(ckpt_path):
        return {"name": name, "seed": seed, "skipped": True, "ckpt": ckpt_path}

    cfg = EnvConfig()
    dev = torch.device("cpu")
    if name == "AeroGraph":
        model = AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="mean", use_scale_feats=True)
        lr, steps, aug = 1.5e-3, STEPS_MAIN, True
    elif name == "Seq2Seq-RL":
        model = Seq2SeqPointerPolicy(dim=64, layers=2, heads=4)
        lr, steps, aug = 5e-4, STEPS_MAIN, True
    elif name == "GAT-DRL":
        model = GATDRLPolicy(dim=64, layers=2, heads=4)
        lr, steps, aug = 1.0e-3, STEPS_MAIN, True
    elif name == "Abl_wo_Aug":
        model = AeroGraphPolicy(dim=64, layers=2, use_g2g=True, agg="mean", use_scale_feats=True)
        lr, steps, aug = 1.5e-3, STEPS_ABL, False
    else:
        raise ValueError(name)

    t0 = time.perf_counter()
    trained, hist = train_pointer_policy(
        model, cfg, seed=seed, num_steps=steps, batch_size=32, lr=lr,
        n_choices=[30, 40, 50], use_aug=aug, val_every=50, device=dev, verbose=False,
    )
    train_s = time.perf_counter() - t0
    torch.save(trained.state_dict(), ckpt_path)
    return {
        "name": name,
        "seed": seed,
        "skipped": False,
        "params": trained.num_params(),
        "size_kb": os.path.getsize(ckpt_path) / 1024.0,
        "train_s": train_s,
        "best_val": hist[-1]["best_val_cost"] if hist else None,
        "ckpt": ckpt_path,
    }


def main():
    jobs = [
        {"name": "AeroGraph", "seed": 3},
        {"name": "AeroGraph", "seed": 4},
        {"name": "Seq2Seq-RL", "seed": 3},
        {"name": "Seq2Seq-RL", "seed": 4},
        {"name": "Abl_wo_Aug", "seed": 3},
        {"name": "Abl_wo_Aug", "seed": 4},
        {"name": "GAT-DRL", "seed": 0},
        {"name": "GAT-DRL", "seed": 1},
        {"name": "GAT-DRL", "seed": 2},
        {"name": "GAT-DRL", "seed": 3},
        {"name": "GAT-DRL", "seed": 4},
    ]
    t_all = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_train_job, j): j for j in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            if res.get("skipped"):
                print(f"  [SKIP] {res['name']:12s} seed={res['seed']}", flush=True)
            else:
                print(
                    f"  [DONE] {res['name']:12s} seed={res['seed']} | params={res['params']} "
                    f"| size={res['size_kb']:.1f}KB | best_val={res['best_val']:.0f} | {res['train_s']:.1f}s",
                    flush=True,
                )
    out_path = os.path.join(ROOT, "results", "train_v4_log.json")
    with open(out_path, "w") as f:
        json.dump({"jobs": results, "total_s": time.perf_counter() - t_all}, f, indent=2)
    print(f"All training finished in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
