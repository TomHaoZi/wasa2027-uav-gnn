"""Finite-size fluctuations of the *actual* first graph message.

A pair of independent clouds gives an unbiased estimate of the trace
of the conditional covariance through half their squared distance. Prefix
coupling across sizes gives paired samples without changing either marginal.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from env import EnvConfig, Instance, make_instance
from model import build_dynamic_features, collate_instances
from paired_stats import adjust_family, contrast
from run_message_probe import SIZES
from run_wasa_v5 import SEEDS, _load_model

OUT = Path(__file__).resolve().parent / "results" / "wasa_concentration.json"
PAIRS = 50
FIRST = 90000
DISJOINT = 10090000
RECEIVERS = {"center": [500.0, 500.0], "corner": [10.0, 10.0]}


def prefix(full, n, receiver):
    """Keep iid uniform sensors except for the fixed receiver, at index zero."""
    inst = Instance(
        full.pos[:n].copy(),
        full.alive[:n],
        full.data[:n],
        full.res_energy[:n],
        full.energy[:n],
        full.depot,
    )
    inst.pos[0] = receiver
    return inst


@torch.no_grad()
def measure(models, instances, cfg):
    data = collate_instances(instances, cfg, torch.device("cpu"))
    node = build_dynamic_features(
        data, cfg, data["depot"], data["alive"], torch.zeros_like(data["alive"])
    )[0]
    weights = data["edge_w"][:, :1]
    denominator = weights.sum(dim=2, keepdim=True)
    rows = []
    for policy in models:
        transformed = policy.layers[0].g2g_lin(torch.nn.functional.gelu(policy.node_in(node)))
        message = (weights.bmm(transformed) / denominator.clamp(min=1e-6)).double().squeeze(1)
        rows.append((0.5 * (message[::2] - message[1::2]).square().sum(dim=1)).tolist())
    return np.array(rows), int((denominator == 0).sum())


def summarize(raw):
    report, tests = {}, {}
    for location in RECEIVERS:
        obs = {n: np.array(raw[location][str(n)]["half_squared_distance"]) for n in SIZES}
        report[location] = {}
        for n, values in obs.items():
            isolated = raw[location][str(n)]["isolated_receivers"]
            if (
                values.shape != (len(SEEDS), PAIRS)
                or not np.isfinite(values).all()
                or np.any(values < 0)
                or not 0 <= isolated <= 2 * PAIRS
            ):
                raise ValueError("invalid conditional variance observations")
            report[location][str(n)] = {
                "rms": float(np.sqrt(values.mean())),
                "rms_by_seed": np.sqrt(values.mean(axis=1)).tolist(),
                "mean_square": float(values.mean()),
                "isolated_fraction": isolated / (2 * PAIRS),
            }
        tests[location] = contrast(obs[500] - obs[50])
    return report, adjust_family(tests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disjoint", action="store_true")
    args = parser.parse_args()
    first = DISJOINT if args.disjoint else FIRST
    output_path = OUT.with_stem(OUT.stem + "_disjoint") if args.disjoint else OUT
    torch.set_num_threads(1)
    cfg = EnvConfig()
    models = [_load_model("AeroGraph", s, torch.device("cpu")) for s in SEEDS]
    clouds = [make_instance(max(SIZES), cfg, seed=first + i) for i in range(2 * PAIRS)]
    raw = {}
    for name, position in RECEIVERS.items():
        raw[name] = {}
        for n in SIZES:
            blocks, isolated = [], 0
            for i in range(0, len(clouds), 10):
                instances = [prefix(x, n, position) for x in clouds[i : i + 10]]
                terms, count = measure(models, instances, cfg)
                blocks.append(terms)
                isolated += count
            raw[name][str(n)] = {
                "half_squared_distance": np.hstack(blocks).tolist(),
                "isolated_receivers": isolated,
            }
    summary, tests = summarize(raw)
    output = {
        "seeds": SEEDS,
        "layer": 1,
        "decision": 1,
        "receiver_m": RECEIVERS,
        "uniform_cloud_seed0": first,
        "prefix_sizes": SIZES,
        "independent_pairs": PAIRS,
        "summary": summary,
        "variance_500_minus_50": tests,
        "by_seed_and_pair": raw,
    }
    output_path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"summary": summary, "tests": tests}, indent=2))


if __name__ == "__main__":
    main()
