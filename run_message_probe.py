"""First-decision message diagnostics for the frozen checkpoints.

Use the actual state and weights of each policy. Compare a normalized message
with its unnormalized numerator at that same state. This is a diagnostic of
magnitude, not a tour-quality comparison between separately trained models.
"""

from __future__ import annotations

import json
from pathlib import Path
import math

import numpy as np
import torch
from torch.nn.functional import gelu

from env import EnvConfig, make_test_suite
from model import build_dynamic_features, collate_instances
from paired_stats import adjust_family, contrast
from run_wasa_v5 import SEEDS, _load_model

OUT = Path(__file__).resolve().parent / "results" / "wasa_message_probe.json"
SIZES = (30, 50, 100, 200, 300, 500)


@torch.no_grad()
def probe(policy, batch, features):
    node, uav, edge, _ = features
    layer = policy.layers[0]
    w = batch["edge_w"]
    h, u = gelu(policy.node_in(node)), gelu(policy.uav_in(uav))
    z = layer.g2g_lin(h)
    numerator = torch.bmm(w, z)
    denom = w.sum(dim=2, keepdim=True).clamp(min=1e-6)
    msg = numerator / denom
    a = layer.a2g_uav_lin(u)[:, None] + layer.a2g_edge_lin(edge)
    norm = lambda x: torch.linalg.vector_norm(x, dim=-1)
    if torch.any(norm(msg).amax(1) > norm(z).amax(1) + 1e-5):
        raise ArithmeticError("message bound violated")
    air = norm(a).mean(1)
    if torch.any(air <= 0):
        raise ValueError("zero aircraft reference")
    slopes = pointer_sensitivity(policy, h, u, edge, w, batch["alive"])
    return {
        k: v.double().tolist()
        for k, v in {
            "mean_norm": norm(msg).mean(1),
            "sum_norm": norm(numerator).mean(1),
            "air_norm": air,
            "mean_to_air": norm(msg).mean(1) / air,
            "sum_to_air": norm(numerator).mean(1) / air,
            "max_message": norm(msg).amax(1),
            "max_feature": norm(z).amax(1),
            **slopes,
        }.items()
    }


def pointer_sensitivity(policy, h, u, edge, weights, uncovered):
    """Hold the encoder fixed and switch only the query's uncovered node pool.

    At the first decision every active sensor is a candidate. The reported
    slope is that of tanh before multiplication by the clipping constant.
    """
    if policy.agg != "mean" or not torch.all(uncovered):
        raise ValueError("the readout probe requires all sensors and the default checkpoint")
    for layer in policy.layers:
        h, u = layer(h, u, weights, edge, uncovered)
    keys = policy.ptr_k(h)
    result = {}
    for name, context in (("mean", h.mean(1)), ("sum", h.sum(1))):
        query = policy.ptr_q(torch.cat([u, context], dim=-1))
        bounded = torch.tanh(torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1) / math.sqrt(policy.dim))
        result["slope_" + name] = (1 - bounded.square()).mean(1)
        result["max_ties_" + name] = ((bounded == bounded.amax(1, keepdim=True)).sum(1) > 1).double()
    return result


def summarize(raw):
    tables = {}
    tests = {}
    slopes = {}
    for n, observations in raw.items():
        if np.any(np.array(observations["max_message"]) > np.array(observations["max_feature"]) + 1e-5):
            raise ValueError("invalid deterministic bound")
        tables[n] = {}
        for key, x in observations.items():
            values = np.asarray(x)
            if values.shape != (5, 50) or not np.isfinite(values).all():
                raise ValueError("invalid probe measurements")
            tables[n][key] = float(values.mean())
            tables[n][key + "_std"] = float(values.mean(axis=1).std(ddof=1))
        tests[n] = contrast(np.subtract(observations["sum_to_air"], observations["mean_to_air"]))
        slopes[n] = contrast(np.subtract(observations["slope_sum"], observations["slope_mean"]))
    return tables, adjust_family(tests), adjust_family(slopes)


def main():
    torch.set_num_threads(1)
    cfg = EnvConfig()
    device = torch.device("cpu")
    models = [_load_model("AeroGraph", s, device) for s in SEEDS]
    raw = {}
    for n in SIZES:
        suite = make_test_suite(n, cfg, num_instances=50, seed0=10000 + n * 100)
        stats = {}
        for i in range(0, len(suite), 5):
            batch = collate_instances(suite[i : i + 5], cfg, device)
            data = build_dynamic_features(
                batch, cfg, batch["depot"], batch["alive"], torch.zeros_like(batch["alive"])
            )
            for seed, policy in enumerate(models):
                for key, values in probe(policy, batch, data).items():
                    stats.setdefault(key, [[] for _ in SEEDS])[seed].extend(values)
        raw[str(n)] = stats
    summary, tests, slopes = summarize(raw)
    output = {
        "seeds": SEEDS,
        "layout": "uniform",
        "topologies": 50,
        "layer": 1,
        "decision": 1,
        "summary": summary,
        "sum_vs_mean": tests,
        "pointer_slope_sum_vs_mean": slopes,
        "by_seed_and_instance": raw,
    }
    OUT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
