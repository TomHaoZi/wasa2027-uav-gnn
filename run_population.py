"""Direct first-message errors against a quadrature population target.

Only the first layer at the first decision, in the square and at the two
positions used in run_concentration.py. See docs/message_bound.md.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import roots_legendre

from env import EnvConfig, make_instance
from experiment_cache import atomic_json
from model import build_dynamic_features, collate_instances
from paired_stats import adjust_family, contrast
from run_concentration import DISJOINT, FIRST, PAIRS, RECEIVERS, SEEDS, SIZES, prefix
from run_wasa_v5 import _load_model

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "wasa_population.json"
MARGIN = 10.0
# Gauss points per angular quadrant, radial interval, payload, charge.
ORDERS = ((10, 10, 4, 4), (20, 20, 8, 8))
CPU = torch.device("cpu")


def corner_integrals(x, y):
    """Area and first radial moment of a unit disk cut by both coordinate axes.

    Coordinates of the center are nonnegative and lie in the quarter disk.
    One quadrant is intact. Two lose circular caps. The remaining quadrant
    is an x by y rectangle, split at the ray connecting the two centers.
    """
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    if np.any((x < 0) | (y < 0) | (x * x + y * y > 1.0 + 1e-13)):
        raise ValueError("expected a sender inside the corner quarter disk")

    def primitive(a, b):
        # Integral of (a sec(theta))^3 from 0 to arctan(b/a), including a=0.
        ratio = np.divide(b, a, out=np.zeros_like(a), where=a > 0)
        return (a * b * np.hypot(a, b) + a**3 * np.arcsinh(ratio)) / 2

    area = np.pi / 4 + x * y
    moment = np.pi / 6 + (primitive(x, y) + primitive(y, x)) / 3
    for a in (x, y):
        b = np.sqrt(np.maximum(0, 1 - a * a))
        phi = np.arcsin(np.minimum(1, a))
        area = area + (phi + a * b) / 2
        moment = moment + (phi + primitive(a, b)) / 3
    return area, moment


def gauss(n, lo=0.0, hi=1.0):
    nodes, weights = roots_legendre(n)
    return lo + (nodes + 1) * (hi - lo) / 2, weights * ((hi - lo) / 2)


def population_nodes(location, cfg, order):
    """Tensor product for the conditional weighted expectation of a sender."""
    side = cfg.area - 2 * MARGIN
    if not 0 < cfg.g2g_range < side / 4 or RECEIVERS != {
        "center": [cfg.area / 2] * 2,
        "corner": [MARGIN] * 2,
    }:
        raise ValueError("quadrature assumes fixed positions and fully interior center senders")
    if location not in RECEIVERS:
        raise ValueError(location)
    angles, radial, bits, charge = order
    phi, wa = gauss(angles, 0, np.pi / 2)
    parts = 4 if location == "center" else 1
    theta = np.concatenate([phi + k * np.pi / 2 for k in range(parts)])
    wa = np.tile(wa, parts)
    u, wr = gauss(radial, 0, np.pi / 2)
    r = np.sin(u)
    wr *= r * np.exp(-r) * np.cos(u)
    payload, wb = gauss(bits, cfg.data_min_bits / cfg.data_max_bits, 1.0)
    battery, wc = gauss(charge, cfg.res_energy_min, cfg.res_energy_max)
    # Normalize over in-range positions only. A sender outside has weight zero.
    w = np.einsum("i,j,k,l->ijkl", wa, wr, wb, wc).ravel()
    w /= w.sum()
    radius, angle = np.meshgrid(r, theta)
    dx, dy = radius * np.cos(angle), radius * np.sin(angle)
    if location == "corner":
        area, moment = corner_integrals(dx, dy)
    else:
        area, moment = np.pi, 2 * np.pi / 3
    mass = area * (cfg.g2g_range / side) ** 2
    x = (RECEIVERS[location][0] + cfg.g2g_range * dx) / cfg.area
    y = (RECEIVERS[location][1] + cfg.g2g_range * dy) / cfg.area
    distance = np.hypot(x, y)
    # All nodes alive and uncovered, aircraft at the origin. Column 13 changes
    # with N. The max-gain coordinate uses the *population* maximum mass.
    fields = (
        x,
        y,
        x,
        y,
        distance,
        distance,
        1,
        1,
        0,
        area / np.pi,
        mass,
        moment / area,
        mass,
        0,
    )
    features = np.empty((len(theta), radial, bits, charge, 16))
    for k, f in enumerate(fields):
        features[..., k] = np.asarray(f)[..., None, None]
    features[..., 14] = payload[:, None]
    features[..., 15] = battery
    return torch.from_numpy(features.reshape(-1, 16)), torch.from_numpy(w)


@torch.no_grad()
def targets(models, cfg, location, order):
    """Evaluate the input and first ground maps in double precision."""
    x, w = population_nodes(location, cfg, order)
    result = {str(n): [] for n in SIZES}
    for model in models:
        # Avoid changing the precision of the policy used for measured clouds.
        node, ground = model.node_in, model.layers[0].g2g_lin
        shift = node.weight[:, 13].double()
        base = torch.nn.functional.linear(x, node.weight.double(), node.bias.double())
        for n in SIZES:
            h = torch.nn.functional.gelu(base + shift * (math.log(n) / math.log(200)))
            # Expectation commutes with the final affine transformation.
            z = torch.nn.functional.linear(w @ h, ground.weight.double(), ground.bias.double())
            result[str(n)].append(z.tolist())
    return result


@torch.no_grad()
def actual_messages(models, cfg, clouds):
    """Get the measured vectors using the released float32 computation."""
    data = collate_instances(clouds, cfg, CPU)
    f = build_dynamic_features(
        data, cfg, data["depot"], data["alive"], torch.zeros_like(data["alive"])
    )[0]
    weights = data["edge_w"][:, :1]
    denom = weights.sum(2, keepdim=True).clamp(min=1e-6)
    vectors = []
    for model in models:
        h = torch.nn.functional.gelu(model.node_in(f))
        signal = weights.bmm(model.layers[0].g2g_lin(h)) / denom
        vectors.append(signal.squeeze(1).double().numpy())
    return np.array(vectors)


def measure(first=FIRST):
    torch.set_num_threads(1)
    cfg = EnvConfig()
    models = [_load_model("AeroGraph", s, CPU) for s in SEEDS]
    clouds = [make_instance(max(SIZES), cfg, seed=first + i) for i in range(2 * PAIRS)]
    data = {}
    for name, point in RECEIVERS.items():
        coarse, fine = (targets(models, cfg, name, order) for order in ORDERS)
        data[name] = {}
        for n in SIZES:
            a = np.hstack(
                [
                    actual_messages(models, cfg, [prefix(c, n, point) for c in clouds[i : i + 10]])
                    for i in range(0, len(clouds), 10)
                ]
            )
            target = np.asarray(fine[str(n)])
            errors = a - target[:, None, :]
            # Store sufficient statistics for a replay of the paired estimates.
            data[name][str(n)] = {
                "target": target.tolist(),
                "coarse_target": coarse[str(n)],
                "squared_error": np.sum(errors * errors, axis=2)
                .reshape(len(SEEDS), PAIRS, 2)
                .tolist(),
                "midpoint_squared_error": np.sum(
                    ((errors[:, ::2] + errors[:, 1::2]) / 2) ** 2, axis=2
                ).tolist(),
                "sample_mean": a.mean(axis=1).tolist(),
            }
            print(name, n, float(np.sqrt((errors**2).sum(axis=2).mean())), flush=True)
    return data


def summarize(data, reference):
    first = reference["uniform_cloud_seed0"]
    if first not in (FIRST, DISJOINT) or reference["seeds"] != SEEDS:
        raise ValueError("unexpected deployment or checkpoint stream")
    comparisons, summary = {}, {}
    max_change = 0.0
    for name in RECEIVERS:
        summary[name] = {}
        pairs = {}
        for size in map(str, SIZES):
            row = data[name][size]
            fine, coarse, mean = (
                np.asarray(row[k]) for k in ("target", "coarse_target", "sample_mean")
            )
            sq = np.asarray(row["squared_error"])
            mid = np.asarray(row["midpoint_squared_error"])
            for a in (fine, coarse, mean):
                if a.shape != (5, 64) or not np.isfinite(a).all():
                    raise ValueError("missing target or sample mean")
            if (
                sq.shape != (5, PAIRS, 2)
                or mid.shape != (5, PAIRS)
                or not np.isfinite(sq).all()
                or not np.isfinite(mid).all()
                or (sq < 0).any()
                or (mid < 0).any()
            ):
                raise ValueError("bad first-message error observations")
            difference = np.linalg.norm(coarse - fine, axis=1)
            max_change = max(float(difference.max()), max_change)
            # Parallelogram identity independently links every error pair to
            # the half squared distance saved by run_concentration.py.
            half = np.asarray(reference["by_seed_and_pair"][name][size]["half_squared_distance"])
            pairs[size] = sq.mean(axis=2)
            np.testing.assert_allclose(pairs[size], mid + half / 2, atol=1e-12, rtol=1e-10)
            mean_offset = np.sum((mean - fine) ** 2, axis=1)
            if (mean_offset > sq.mean(axis=(1, 2)) + 1e-12).any():
                raise ValueError("mean offset exceeds mean squared error")
            summary[name][size] = {
                "rmse": float(np.sqrt(sq.mean())),
                "rmse_by_seed": np.sqrt(sq.mean(axis=(1, 2))).tolist(),
                "sample_mean_offset_norm_by_seed": np.sqrt(mean_offset).tolist(),
                "quadrature_change_by_seed": difference.tolist(),
            }
        comparisons[name] = contrast(pairs["500"] - pairs["50"])
    return {
        "seeds": SEEDS,
        "sizes": list(SIZES),
        "cloud_seed0": first,
        "independent_pairs": PAIRS,
        "receiver_m": RECEIVERS,
        "orders": [list(x) for x in ORDERS],
        "maximum_target_change": max_change,
        "summary": summary,
        "tests": adjust_family(comparisons),
        "observations": data,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="check existing message errors")
    parser.add_argument("--disjoint", action="store_true")
    args = parser.parse_args()
    suffix = "_disjoint" if args.disjoint else ""
    output_path = OUT.with_stem(OUT.stem + suffix)
    first = DISJOINT if args.disjoint else FIRST
    reference = json.loads((RESULTS / f"wasa_concentration{suffix}.json").read_text())
    if reference["uniform_cloud_seed0"] != first:
        raise ValueError("incorrect variance series")
    if args.verify:
        result = json.loads(output_path.read_text())
        if summarize(result["observations"], reference) != result:
            raise ValueError("population error summaries differ")
    else:
        result = summarize(measure(first), reference)
        atomic_json(output_path, result)
    print("Maximum target change", result["maximum_target_change"])
