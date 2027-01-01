"""Replay the single-start comparators with five genuine restart streams."""

from __future__ import annotations

import math

import numpy as np

from disk_routes import TangentRouteEnv
from env import EnvConfig, UAVWSNEnv, make_instance
from realistic_env import RealisticChannelNFZConfig, make_nfz_and_channel
from run_classical import INSTANCES, KM, SEEDS, SUITES, methods
from run_replication import record
from run_survival_grid import COUNT, FIRST, trajectory


def verify_order(inst, env, observation):
    """Require the stored tour itself, before any cleanup, to be feasible."""
    order = observation["order"]
    if (
        not order
        or len(order) != len(set(order))
        or any(
            type(i) is not int or not 0 <= i < len(inst.alive) or not inst.alive[i] for i in order
        )
    ):
        raise ValueError("classical route contains an invalid head")
    metrics = env.evaluate(inst, order)
    if metrics["collection_ratio"] != 1:
        raise ValueError("classical route leaves active sensors uncovered")
    replay = record(metrics)
    for key, value in replay.items():
        if not math.isclose(value, observation[key], rel_tol=1e-11, abs_tol=1e-9):
            raise ValueError(f"incorrect route metric {key}: {value} vs {observation[key]}")


def verify_suite(case, block, old, grid):
    n, layout, first = SUITES[case]
    if (block["n"], block["layout"], block["instance_seed0"]) != (n, layout, first):
        raise ValueError("misaligned classical layout")
    data = block["by_seed_and_instance"]
    if len(data) != len(SEEDS) or any(len(row) != INSTANCES for row in data):
        raise ValueError("wrong classical sample size")
    plan = set(methods(case))
    env = UAVWSNEnv(EnvConfig())
    for i in range(INSTANCES):
        inst = make_instance(n, env.cfg, seed=first + i, layout=layout)
        for s in SEEDS:
            row = data[s][i]
            if row.keys() != plan:
                raise ValueError("missing or unexpected classical solvers")
            for method, observation in row.items():
                verify_order(inst, env, observation)
                if s == 0 and method in old[i]:
                    for field in (
                        "cost_J",
                        "heads",
                        "uav_J",
                        "balanced_node_J",
                        "length_m",
                    ):
                        if observation[field] != old[i][method][field]:
                            raise ValueError("reference seed differs from the single-run replay")
            if row["Greedy+2opt"]["order"] != data[0][i]["Greedy+2opt"]["order"]:
                raise ValueError("deterministic greedy order changed with seed")
            if row[KM]["cost_J"] != grid[s][i]["candidate_costs_J"][0]:
                raise ValueError("K-means differs from first grid proposal")
    return data


def verify_lifetime(block, old):
    rows = block["by_seed_and_instance"]
    if block["instance_seed0"] != FIRST or len(rows) != len(SEEDS):
        raise ValueError("incorrect lifetime layouts or seeds")
    for s, series in enumerate(rows):
        if len(series) != COUNT:
            raise ValueError("incomplete lifetime reference")
        for i, row in enumerate(series):
            if trajectory("fixed", s, i, stored=row["orders"]) != row:
                raise ValueError("inconsistent K-means lifetime trace")
            if s == 0 and any(row[k] != value for k, value in old[i].items()):
                raise ValueError("single-run K-means trace differs from seed zero")
    return rows


def urban_kmeans(data, urban):
    """Score all first K-means tours under the same obstacles and channel.

    The Euclidean constructor is independent of the environment used to score
    it. Check that this exactly recovers each independently generated first restart.
    """
    cfg, rcfg = EnvConfig(), RealisticChannelNFZConfig()
    n, layout, first = SUITES["uniform100"]
    if urban["instance_seed0"] != first or urban["instances"] != INSTANCES:
        raise ValueError("unexpected urban seed stream")
    scores = np.empty((len(SEEDS), INSTANCES))
    for i in range(INSTANCES):
        inst = make_instance(n, cfg, seed=first + i, layout=layout)
        scene = make_nfz_and_channel(inst, cfg, rcfg, seed=urban["scene_seed0"] + i)
        joint = TangentRouteEnv(cfg, rcfg, scene, inst.depot)
        for s in SEEDS:
            order = data[s][i][KM]["order"]
            if order != urban["orders_by_seed_and_instance"][s][i]["km"]:
                raise ValueError("urban K-means changed its first route")
            m = joint.evaluate(inst, order)
            if m["collection_ratio"] != 1:
                raise ValueError("classical route lost coverage in urban replay")
            scores[s, i] = m["weighted_energy_J"]
    np.testing.assert_allclose(
        scores, urban["by_seed_and_instance"]["km_joint_J"], rtol=1e-11
    )
    return {
        "by_seed_and_instance_J": scores.tolist(),
        "mean_J": float(scores.mean()),
        "std_J": float(scores.mean(axis=1).std(ddof=1)),
    }


def verify_classical(doc, replay, grid, urban):
    if doc["seeds"] != SEEDS or doc["scaling"].keys() != SUITES.keys():
        raise ValueError("incorrect classical protocol")
    scaling = {
        case: verify_suite(
            case,
            doc["scaling"][case],
            replay["scaling"][case]["baselines"],
            grid["scenes"][case]["by_seed_and_instance"],
        )
        for case in SUITES
    }
    lifetime = verify_lifetime(doc["lifetime"], replay["lifetime"][KM][0])
    return scaling, lifetime, urban_kmeans(scaling["uniform100"], urban)
