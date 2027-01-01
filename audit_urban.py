"""Check every selected urban tour and the full set of available legs.

The historical approximation adds a separate excess length for each disk.
This can fail on long multi-obstacle legs even when it is close on selected
tours. Waypoint 0 below is the depot, waypoints 1..N are hover points.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from disk_routes import TangentRouteEnv
from env import EnvConfig, make_instance
from experiment_cache import atomic_json
from realistic_env import RealisticChannelNFZConfig, RealisticUAVWSNEnv, make_nfz_and_channel
from run_search_control import INSTANCES, SEEDS, K

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "wasa_urban_geometry.json"
N = 100
TOL_M = 1e-6


def triangle(matrix):
    """Largest direct length minus a two-leg path on the same waypoints."""
    error = matrix[:, None, :] - (matrix[:, :, None] + matrix[None, :, :])
    idx = np.unravel_index(error.argmax(), error.shape)
    return {"waypoints": list(map(int, idx)), "excess_m": float(error[idx])}


def compare_legs(points, proxy, joint):
    """Test all unordered legs, including those unvisited by any policy."""
    n = len(points)
    i, j = np.triu_indices(n, k=1)
    additive = np.zeros((n, n))
    additive[i, j] = [
        proxy._nfz_leg_length(points[a], points[b]) for a, b in zip(i, j, strict=True)
    ]
    additive[j, i] = additive[i, j]
    lengths = joint.distances
    direct = np.linalg.norm(points[i] - points[j], axis=1)
    if (
        not np.isfinite(lengths).all()
        or not np.isfinite(additive).all()
        or (np.diag(lengths) != 0).any()
        or (lengths != lengths.T).any()
        or (lengths[i, j] < direct - TOL_M).any()
    ):
        raise ValueError("invalid joint distances")
    triple = triangle(lengths)
    if triple["excess_m"] > TOL_M:
        raise ValueError("joint distances violate the triangle inequality")
    signed = additive[i, j] - lengths[i, j]
    delta = np.abs(signed)
    worst = int(delta.argmax())
    a, b = int(i[worst]), int(j[worst])
    return {
        "legs": len(i),
        "over_1cm": int((delta > 0.01).sum()),
        "mean_abs_m": float(delta.mean()),
        "max_abs_m": float(delta[worst]),
        "worst": {
            "waypoints": [a, b],
            "direct_m": float(direct[worst]),
            "additive_m": float(additive[a, b]),
            "joint_m": float(lengths[a, b]),
        },
        "joint_triangle": triple,
        "additive_triangle": triangle(additive),
    }


def verify_tour(inst, env, order):
    if not order or any(type(i) is not int or i < 0 or i >= len(inst.pos) for i in order):
        raise ValueError("invalid stored urban order")
    m = env.evaluate(inst, order)
    if m["n_ch"] != len(order) or m["collection_ratio"] != 1:
        raise ValueError("incomplete urban tour or repeated head")
    return m


def verify_scores(inst, proxy, joint, orders, reported):
    a0, a1 = orders["aero_proxy"], orders["aero_joint"]
    k0, k1 = orders["km"], orders["km16_joint"]
    old = verify_tour(inst, proxy, a0)
    rescored = verify_tour(inst, joint, a0)
    new = verify_tour(inst, joint, a1)
    km = verify_tour(inst, joint, k0)
    expected = {
        "aero_proxy_J": old["weighted_energy_J"],
        "aero_rescored_J": rescored["weighted_energy_J"],
        "aero_joint_J": new["weighted_energy_J"],
        "aero_delta_m": rescored["route_length_m"] - old["route_length_m"],
        "aero_detour_m": new["detour_m"],
        "km_proxy_J": verify_tour(inst, proxy, k0)["weighted_energy_J"],
        "km_joint_J": km["weighted_energy_J"],
        "km_detour_m": km["detour_m"],
        "km16_joint_J": verify_tour(inst, joint, k1)["weighted_energy_J"],
    }
    if expected.keys() != reported.keys():
        raise ValueError("missing urban observations")
    for key, value in expected.items():
        if not math.isclose(value, reported[key], rel_tol=1e-11, abs_tol=1e-8):
            raise ValueError("mismatched urban metric " + key)
    if expected["km16_joint_J"] > expected["km_joint_J"]:
        raise ValueError("K-means search worsened the first proposal")
    return abs(float(expected["aero_delta_m"]))


def audit(data):
    if (
        data["seeds"] != SEEDS
        or data["instances"] != INSTANCES
        or data["proposals"] != K
        or (data["instance_seed0"], data["scene_seed0"]) != (20000, 50000)
    ):
        raise ValueError("changed urban protocol")
    orders = data["orders_by_seed_and_instance"]
    raw = data["by_seed_and_instance"]
    if len(orders) != len(SEEDS) or any(len(row) != INSTANCES for row in orders):
        raise ValueError("missing urban tours")
    if any(np.shape(values) != (len(SEEDS), INSTANCES) for values in raw.values()):
        raise ValueError("missing urban scores")
    cfg, rcfg = EnvConfig(), RealisticChannelNFZConfig()
    results = []
    for i in range(INSTANCES):
        inst = make_instance(N, cfg, seed=data["instance_seed0"] + i)
        scene = make_nfz_and_channel(inst, cfg, rcfg, seed=data["scene_seed0"] + i)
        if len(scene["nfz_centers"]) != rcfg.n_nfz:
            raise ValueError("missing exclusion disk")
        points = np.vstack([inst.depot, scene["hover_pos"]])
        joint = TangentRouteEnv(cfg, rcfg, scene, inst.depot)
        proxy = RealisticUAVWSNEnv(cfg, rcfg, scene)
        row = compare_legs(points, proxy, joint)
        row["layout"] = i
        row["selected_abs_m"] = [
            verify_scores(
                inst,
                proxy,
                joint,
                orders[s][i],
                {key: values[s][i] for key, values in raw.items()},
            )
            for s in SEEDS
        ]
        results.append(row)
    largest = max(max(r["selected_abs_m"]) for r in results)
    if not math.isclose(largest, data["summary"]["largest_abs_change_m"], abs_tol=1e-8):
        raise ValueError("selected-tour maximum changed")
    return {
        "seeds": SEEDS,
        "instances": INSTANCES,
        "indexing": "0 is depot, 1..N correspond to hover positions of nodes 0..N-1",
        "summary": {
            "legs": sum(r["legs"] for r in results),
            "over_1cm": sum(r["over_1cm"] for r in results),
            "max_abs_leg_m": max(r["max_abs_m"] for r in results),
            "selected_max_abs_m": largest,
            "max_triangle_joint_m": max(r["joint_triangle"]["excess_m"] for r in results),
            "max_triangle_additive_m": max(r["additive_triangle"]["excess_m"] for r in results),
        },
        "by_layout": results,
    }


def verify_or_write(data, write):
    report = audit(data)
    if write:
        atomic_json(OUT, report, indent=2)
    elif not OUT.is_file() or json.loads(OUT.read_text()) != report:
        raise ValueError("geometry report no longer agrees with the tours")
    return report["summary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    data = json.loads((RESULTS / "wasa_urban_validation.json").read_text())
    print(verify_or_write(data, not args.verify))
