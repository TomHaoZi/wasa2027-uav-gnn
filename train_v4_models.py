"""Fill missing primary five-seed checkpoints without replacing existing weights."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch

from env import EnvConfig
from experiment_cache import atomic_json
from model import AeroGraphPolicy, GATDRLPolicy, Seq2SeqPointerPolicy
from train_utils import train_pointer_policy

ROOT = str(Path(__file__).resolve().parent)
CKPT_DIR = os.path.join(ROOT, "results", "checkpoints_v3")
os.makedirs(CKPT_DIR, exist_ok=True)

STEPS_MAIN = 450
STEPS_ABL = 400


def _train_job(job: dict) -> dict:
    torch.set_num_threads(2)
    name = job["name"]
    seed = job["seed"]
    torch.manual_seed(seed)
    ckpt_path = os.path.join(CKPT_DIR, f"{name}_seed{seed}.pt")
    if os.path.exists(ckpt_path):
        return {
            "name": name,
            "seed": seed,
            "skipped": True,
            "ckpt": os.path.relpath(ckpt_path, ROOT),
        }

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
        model,
        cfg,
        seed=seed,
        num_steps=steps,
        batch_size=32,
        lr=lr,
        n_choices=[30, 40, 50],
        use_aug=aug,
        val_every=50,
        device=dev,
        verbose=False,
    )
    train_s = time.perf_counter() - t0
    target = Path(ckpt_path)
    temp = target.with_suffix(f".{os.getpid()}.tmp")
    try:
        torch.save(trained.state_dict(), temp)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return {
        "name": name,
        "seed": seed,
        "skipped": False,
        "params": trained.num_params(),
        "size_kb": os.path.getsize(ckpt_path) / 1024.0,
        "train_s": train_s,
        "best_val": hist[-1]["best_val_cost"] if hist else None,
        "ckpt": os.path.relpath(ckpt_path, ROOT),
    }


def main():
    jobs = [
        {"name": name, "seed": seed}
        for name in ("AeroGraph", "Seq2Seq-RL", "GAT-DRL", "Abl_wo_Aug")
        for seed in range(5)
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
    if all(r["skipped"] for r in results):
        return
    # The historical log identifies the original checkpoint validation scores.
    # A replacement has a new initialization and cannot fill in that history.
    out_path = Path(ROOT) / "results" / "train_v4_recovery.json"
    atomic_json(out_path, {"jobs": results, "total_s": time.perf_counter() - t_all}, indent=2)
    print(f"All training finished in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
