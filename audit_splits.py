"""Replay the deterministic instance-seed streams and check for test reuse.

The unit of an input stream here is (number of sensors, layout, instance seed).
This deliberately flags a shared geometry even if failure masks differ.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from env import EnvConfig, make_instance
from run_concentration import DISJOINT, PAIRS, SIZES
from run_concentration import FIRST as CLOUD_FIRST
from run_heldout import COHORTS, N
from run_insertion import FIRST as INSERT_FIRST
from run_insertion import N as INSERT_N
from run_paired_ablation import TRAIN
from run_search_control import INSTANCES, SCENES
from run_survival_grid import COUNT as LIFE_COUNT
from run_survival_grid import FIRST as LIFE_FIRST
from run_wasa_v5 import SEEDS
from train_utils import _sample_train_batch

DEPLOYMENTS = {
    **SCENES,
    "insertion": (INSERT_N, "uniform", INSERT_FIRST),
    **{
        name + "_" + layout: (N, layout, seed)
        for name, starts in COHORTS.items()
        for layout, seed in starts.items()
    },
}
OUT = Path(__file__).resolve().parent / "results" / "wasa_splits.json"


def identify(n, cfg, *, seed, layout, fail_ratio):
    return n, layout, seed


def geometric_check():
    """Compare the old float32 predicate with the simulator's radius test."""
    import torch

    torch.set_num_threads(1)
    samples = [(n, layout, first, 220.0) for n, layout, first in DEPLOYMENTS.values()]
    samples.extend(
        (100, "uniform", first, r)
        for first, r in (
            (50000, 220.0),
            (60000, 180.0),
            (60000, 220.0),
            (60000, 260.0),
            (20100, 220.0),
            (20200, 220.0),
        )
    )
    shifts = 0
    duplicate_layouts = 0
    nearest = np.inf
    for n, layout, first, r in samples:
        cfg = EnvConfig(g2g_range=r)
        for i in range(INSTANCES):
            inst = make_instance(n, cfg, seed=first + i, layout=layout)
            if len(np.unique(inst.pos, axis=0)) != n:
                duplicate_layouts += 1
            x = torch.from_numpy(inst.pos.astype(np.float32))
            d = np.linalg.norm(inst.pos[:, None] - inst.pos[None, :], axis=-1)
            old = (torch.linalg.norm(x[:, None] - x[None, :], dim=-1) <= r + 1e-6).numpy()
            shifts += int(np.count_nonzero(old != (d <= r + 1e-9)))
            nearest = min(nearest, float(np.abs(d - r).min()))
    return {
        "layout_range_checks": len(samples) * INSTANCES,
        "changed_directed_links": shifts,
        "coincident_position_layouts": duplicate_layouts,
        "closest_to_threshold_m": nearest,
    }


def deployment_streams():
    """Distinct layout draws, excluding intentional reuse by multiple methods."""
    return {
        **{key: (*spec, INSTANCES) for key, spec in DEPLOYMENTS.items()},
        "lifetime": (100, "uniform", LIFE_FIRST, LIFE_COUNT),
        "sensitivity": (100, "uniform", 60000, 50),
        "pre": (100, "uniform", 20200, 50),
        "cloud": (max(SIZES), "uniform", CLOUD_FIRST, 2 * PAIRS),
        "cloud_disjoint": (max(SIZES), "uniform", DISJOINT, 2 * PAIRS),
    }


def stream_matches(draws):
    """Find reused raw generator seeds even when size or distribution changes.

    Uniform deployments draw all positions before generating any other fields.
    Matching seeds can therefore reproduce an entire prefix of coordinates.
    For the cloud diagnostics the fixed receiver replaces the first draw.
    """
    cfg = EnvConfig()
    streams = deployment_streams()
    by_seed = {}
    for suite, (n, layout, first, count) in streams.items():
        for i in range(count):
            by_seed.setdefault(first + i, []).append((suite, i, n, layout))

    # Additional randomness for conditions other than the sensor layouts.
    for label, first, count in (
        ("urban_scene", 50000, INSTANCES),
        ("mid_mask", 77000, INSTANCES),
        ("wind_direction", 66000, 1),
        ("burst_loads", 68000, 1),
    ):
        for i in range(count):
            by_seed.setdefault(first + i, []).append((label, i, None, None))

    dropped = {name: set() for name in streams}
    hits = []
    for seed, fold, n, layout, key in draws:
        if key not in by_seed:
            continue
        train = make_instance(n, cfg, seed=key, layout=layout)
        train_points = set(map(tuple, train.pos))
        for name, i, size, family in by_seed[key]:
            record = {
                "training_seed": seed,
                "split": fold,
                "source_size": n,
                "source_layout": layout,
                "generator_seed": key,
                "target": name,
                "index": i,
            }
            if size is not None:
                test = make_instance(size, cfg, seed=key, layout=family)
                points = test.pos[1:] if name.startswith("cloud") else test.pos
                record["matching_coordinates"] = len(train_points & set(map(tuple, points)))
                record["target_size"] = size
                record["target_layout"] = family
            hits.append(record)
            indices = dropped.setdefault(name, set())
            if name in ("wind_direction", "burst_loads"):
                indices.update(range(INSTANCES))
            else:
                indices.add(i)
    exclude = {tag: sorted(values) for tag, values in dropped.items() if values}
    if any("disjoint" in tag for tag in exclude):
        raise ValueError("unexpected generator reuse in the additional replication")
    # Reuse across tests matters even if the stream is disjoint from training.
    shared = Counter(
        tuple(item[0] for item in suites if item[2] is not None)
        for suites in by_seed.values()
        if sum(item[2] is not None for item in suites) > 1
    )
    return {
        "layout_streams": streams,
        "scope": "Generator identity across sizes, layouts and environmental conditions. Exclude the entire matched unit for every affected method and seed.",
        "hits": hits,
        "distinct_generator_seeds": len({row["generator_seed"] for row in hits}),
        "exclude_indices": exclude,
        "shared_test_seeds": [
            {"streams": names, "count": count} for names, count in sorted(shared.items())
        ],
    }


def audit():
    test = {
        (n, layout, first + i)
        for n, layout, first in DEPLOYMENTS.values()
        for i in range(INSTANCES)
    }
    if len(test) != len(DEPLOYMENTS) * INSTANCES:
        raise ValueError("overlap between main and held-out test deployments")
    output = {}
    draws = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        validation = np.random.default_rng(9000 + seed)
        val = [
            (n, "clustered" if k % 3 == 0 else "uniform", int(validation.integers(0, 10_000_000)))
            for n in TRAIN["n_choices"]
            for k in range(16)
        ]
        train = []
        cfg = EnvConfig()
        with patch("train_utils.make_instance", identify):
            for _ in range(TRAIN["num_steps"]):
                train.extend(
                    _sample_train_batch(
                        TRAIN["batch_size"], TRAIN["n_choices"], cfg, rng, use_aug=TRAIN["use_aug"]
                    )
                )
        for label, series in (("training", train), ("validation", val)):
            draws.extend((seed, label, *t) for t in series)
        shared = sorted((set(val) | set(train)) & test)
        if shared:
            raise ValueError(f"overlap for seed {seed}: {shared}")
        output[str(seed)] = {
            "train_draws": len(train),
            "distinct_train": len(set(train)),
            "train_sizes": dict(Counter(n for n, layout, s in train)),
            "validation_count": len(val),
            "train_validation_overlap": len(set(train) & set(val)),
            "train_test_overlap": len(set(train) & test),
            "validation_test_overlap": len(set(val) & test),
        }
    return {
        "seeds": SEEDS,
        "training": TRAIN,
        "validation_per_size": 16,
        "test_geometries": len(test),
        "deployment_streams": DEPLOYMENTS,
        "by_seed": output,
        "geometry": geometric_check(),
        "cross_size": stream_matches(draws),
    }


if __name__ == "__main__":
    report = audit()
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("No duplicated (size, layout, seed) triples between training or validation and the main tests.")
    print("Cross-size generator matches", report["cross_size"]["exclude_indices"])
