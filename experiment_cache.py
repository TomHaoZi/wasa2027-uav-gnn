"""Guard optional restarts against a mix of models, protocols or partial writes."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parent


def atomic_json(path: Path, document, *, indent=None):
    """Write complete JSON before replacing either a shard or a release file."""
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        text = json.dumps(
            document,
            indent=indent,
            allow_nan=False,
            separators=(",", ":") if indent is None else None,
        )
        temp.write_text(text + "\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def fingerprint(sources, methods, seeds, workers):
    # Include the modules shared between the two long-running suites.
    files = {
        "model.py",
        "jpr.py",
        "env.py",
        "baselines.py",
        "run_wasa_v5.py",
        "realistic_env.py",
        "run_search_control.py",
        "paired_stats.py",
        "exact_small.py",
        "experiment_cache.py",
        *sources,
    }
    files.update(f"results/checkpoints_v3/{name}_seed{seed}.pt" for name in methods for seed in seeds)
    return {
        "workers": workers,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "libraries": {
            k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "inputs": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sorted(files)},
    }


def prepare(directory: Path, paths: list[Path], inputs: dict, resume: bool):
    """Return a mask of jobs that need work. An ordinary run starts fresh."""
    if not paths or len(set(paths)) != len(paths) or any(p.parent != directory for p in paths):
        raise ValueError("expected distinct local cache paths")
    directory.mkdir(exist_ok=True, parents=True)
    header = directory / "inputs.json"
    if resume:
        if not header.exists() or json.loads(header.read_text()) != inputs:
            raise ValueError("experiment inputs changed or missing. Start without --resume")
    else:
        header.unlink(missing_ok=True)
        for path in paths:
            path.unlink(missing_ok=True)
        atomic_json(header, inputs, indent=2)
    return [not path.is_file() for path in paths]
