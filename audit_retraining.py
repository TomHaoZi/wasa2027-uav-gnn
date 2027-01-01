"""Replay seeded training in a directory initially containing only Python source.

No new statistical observations are added. Compare named tensors and the complete
score arrays with the released results after each group of training jobs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from experiment_cache import atomic_json
from fit_controls import METHODS, checkpoint, load_state, tensor_digest
from run_paired_ablation import COUNT, POOLS, SCALES, SEEDS

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "wasa_retraining.json"
STAGES = (*POOLS, "refits")
LAST_REPLAY = "5abb3dba910fb51cf445d0f3984c1e9d4c71b379"
FILES = (
    "audit_checkpoints.py",
    "baselines.py",
    "env.py",
    "exact_small.py",
    "experiment_cache.py",
    "fit_controls.py",
    "jpr.py",
    "model.py",
    "paired_stats.py",
    "realistic_env.py",
    "run_paired_ablation.py",
    "run_replication.py",
    "run_search_control.py",
    "run_wasa_v4_part1.py",
    "run_wasa_v4_part2.py",
    "run_wasa_v5.py",
    "train_utils.py",
)


def digest(data):
    content = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()


def source_hashes(folder):
    return {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in FILES
    }


def arguments(stage, workers):
    if stage == "refits":
        return ["fit_controls.py", "--fit", "--workers", str(workers)]
    if stage not in POOLS:
        raise ValueError("unknown pooling experiment")
    return [
        "run_paired_ablation.py",
        "--retrain",
        "--pooling",
        stage,
        "--workers",
        str(workers),
    ]


def evidence(folder, stage):
    """Read the numerical output only after the corresponding subprocess exits."""
    refit = stage == "refits"
    name = "wasa_refit_training.json" if refit else POOLS[stage][1]
    log = json.loads((folder / name).read_text())
    if log["seeds"] != SEEDS:
        raise ValueError("training seeds differ")
    models = {}
    scores = 0
    if refit:
        for method in METHODS:
            rows = log["policies"][method]
            if [r["seed"] for r in rows] != SEEDS:
                raise ValueError("missing refit seed")
            for row in rows:
                rel = checkpoint(method, row).relative_to(RESULTS)
                key = f"{method}/{row['seed']}"
                models[key] = tensor_digest(load_state(folder / rel))
                if models[key] != row["selected_sha256"]:
                    raise ValueError(f"selected parameters differ for {key}")
                scores += sum(map(len, row["by_size_J"].values()))
    else:
        for mode in POOLS[stage][0]:
            for seed in SEEDS:
                path = folder / "checkpoints_paired" / f"{mode}_seed{seed}.pt"
                models[f"{mode}/{seed}"] = tensor_digest(load_state(path))
            for n in SCALES:
                values = np.asarray(
                    log["uniform"][str(n)][mode]["by_seed_and_instance_J"]
                )
                if values.shape != (len(SEEDS), COUNT) or not np.isfinite(values).all():
                    raise ValueError("incorrect rollout array")
                scores += values.size
    return {
        "file": name,
        "json_content_sha256": digest(log),
        "named_parameter_sha256": models,
        "fits": len(models),
        "selected_validation_cases" if refit else "greedy_tours": scores,
    }


def verify(record, *, partial=False):
    stages = record["verified_stages"]
    complete = len(stages) == len(STAGES)
    if (
        not stages
        or stages != list(STAGES[: len(stages)])
        or record["complete"] != complete
    ):
        raise ValueError("invalid training replay stages")
    if not complete and not partial:
        raise ValueError("retraining has not finished")
    if record["source_sha256"] != source_hashes(ROOT):
        raise ValueError("training sources changed")
    if set(stages) != set(record["matches"]):
        raise ValueError("incomplete training comparison")
    for stage in stages:
        if record["matches"][stage] != evidence(RESULTS, stage):
            raise ValueError("retraining evidence differs in " + stage)
    return sum(v["fits"] for v in record["matches"].values())


def check_prefix(earlier, final, count):
    """Compare all evidence accumulated by one published stage."""
    if not 1 <= count <= len(STAGES):
        raise ValueError("invalid number of published stages")
    stages = list(STAGES[:count])
    if earlier != {
        **final,
        "verified_stages": stages,
        "matches": {key: final["matches"][key] for key in stages},
        "complete": count == len(STAGES),
    }:
        raise ValueError("published training evidence or metadata changed")


def history(final):
    """Read the original replay commits without touching the working tree."""
    path = OUT.relative_to(ROOT).as_posix()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    commits = git("log", "--reverse", "--format=%H", LAST_REPLAY, "--", path).decode().split()
    if len(commits) != len(STAGES) or commits[-1] != LAST_REPLAY:
        raise ValueError("the full Git history of the training replay is required")
    for i, commit in enumerate(commits, start=1):
        snapshot = json.loads(git("cat-file", "blob", commit + ":" + path))
        check_prefix(snapshot, final, i)
        print(commit, sum(v["fits"] for v in snapshot["matches"].values()), "matched fits")


def save_record(record):
    """An interrupted repeat must not truncate a longer published audit."""
    if not record["complete"] and OUT.exists():
        previous = json.loads(OUT.read_text())
        if len(previous["verified_stages"]) >= len(record["verified_stages"]):
            return
    atomic_json(OUT, record, indent=2)


def replay(workers, *, save=False):
    if workers < 1:
        raise ValueError("expected a positive number of workers")
    threads = {
        k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }
    env = {**os.environ, **threads}
    env.pop("PYTHONPATH", None)
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build, prefix="training-") as directory:
        folder = Path(directory)
        for name in FILES:
            shutil.copyfile(ROOT / name, folder / name)
        inputs = source_hashes(folder)
        if set(p.name for p in folder.iterdir()) != set(
            FILES
        ) or inputs != source_hashes(ROOT):
            raise ValueError("expected a clean source-only copy")
        record = {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "workers": workers,
            "thread_limits": threads,
            "source_sha256": inputs,
            "verified_stages": [],
            "matches": {},
        }
        for stage in STAGES:
            print("Replaying", stage, flush=True)
            # No user packages or Python path from the original source tree.
            subprocess.run(
                [sys.executable, "-E", "-s", *arguments(stage, workers)],
                cwd=folder,
                env=env,
                check=True,
            )
            actual = evidence(folder / "results", stage)
            expected = evidence(RESULTS, stage)
            if actual != expected:
                raise ValueError("parameter or observation mismatch in " + stage)
            if inputs != source_hashes(folder) or inputs != source_hashes(ROOT):
                raise ValueError("training source changed during the replay")
            record["matches"][stage] = actual
            record["verified_stages"].append(stage)
            record["complete"] = stage == STAGES[-1]
            if save:
                save_record(record)
            print("Verified", stage, actual["fits"], "seeded fits", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true", help="repeat all seeded training")
    modes.add_argument(
        "--history", action="store_true", help="verify every original replay commit in Git"
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--save", action="store_true", help="record each completed stage in results/"
    )
    modes.add_argument(
        "--partial", action="store_true", help="check a published interim record"
    )
    args = parser.parse_args()
    if args.save and not args.run:
        parser.error("--save requires --run")
    record = (
        replay(args.workers, save=args.save)
        if args.run
        else json.loads(OUT.read_text())
    )
    count = verify(record, partial=args.partial)
    if args.history:
        history(record)
    print(f"Matched {count} training runs across {len(record['matches'])} stages.")


if __name__ == "__main__":
    main()
