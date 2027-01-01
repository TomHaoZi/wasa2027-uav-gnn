"""Optimal extensions of the 1,500 returned small-instance tours.

The protocol in docs/extensions.md fixes the two contrasts per layout and
comparator. Compare greedy insertion with preserving the old order, preserving
only the old set and finally allowing arbitrary feasible tours.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from env import EnvConfig, UAVWSNEnv, make_instance
from experiment_cache import atomic_json
from insertion import InsertionCosts, TOL, W
from paired_stats import adjust_family, contrast
from run_exact_gaps import (
    CASES,
    METHODS,
    RESULTS,
    TOL_J,
    TOL_M,
    Optima,
    check_equal,
    score,
)
from run_search_control import INSTANCES, K, SCENES, SEEDS

OUT = RESULTS / "wasa_extensions.json"
TERMS = ("greedy", "order", "retained", "after")


def distances(oracle, ids, head):
    """Endpoints are the optional nodes followed by the most recent mandatory stop."""
    if head is None:
        d = np.empty((len(ids) + 1, len(ids) + 1))
        d[:-1, :-1] = oracle.d[np.ix_(ids, ids)]
        d[-1, :-1] = d[:-1, -1] = oracle.depot[ids]
        d[-1, -1] = 0.0
        return d
    endpoints = [*ids, head]
    return oracle.d[np.ix_(endpoints, endpoints)]


def optional_nodes(oracle, order):
    n = len(oracle.depot)
    if (
        not order
        or len(order) != len(set(order))
        or any(type(j) is not int or not 0 <= j < n for j in order)
    ):
        raise ValueError("expected a nonempty tour of distinct sensors")
    mask = sum(1 << j for j in order)
    if not np.isfinite(oracle.cost[mask]):
        raise ValueError("tour does not cover the deployment")
    ids = [j for j in range(n) if j not in order]
    bits = 1 << np.arange(len(ids))
    masks = np.arange(1 << len(ids))
    return ids, bits, masks


def ordered_paths(oracle, order):
    """State (p,S,j) visits the first p mandatory stops and optional subset S.

    j is either a member of S or the last mandatory stop (index -1). At p=0
    the latter denotes the depot, which can end only the empty prefix.
    """
    ids, bits, masks = optional_nodes(oracle, order)
    sizes = np.bitwise_count(masks)
    layer = [masks[sizes == k] for k in range(len(ids))]
    paths = np.full((len(order) + 1, len(masks), len(ids) + 1), np.inf)
    paths[0, 0, -1] = 0.0
    for p, head in enumerate([None, *order]):
        d = distances(oracle, ids, head)
        for row in layer:
            for j, bit in enumerate(bits):
                prev = row[(row & bit) == 0]
                paths[p, prev | bit, j] = np.min(paths[p, prev] + d[:, j], axis=1)
        if p < len(order):
            nxt = order[p]
            edge = np.r_[
                oracle.d[ids, nxt], oracle.depot[nxt] if not p else oracle.d[head, nxt]
            ]
            paths[p + 1, :, -1] = np.min(paths[p] + edge, axis=1)
    return paths


def check_ordered(oracle, order, paths):
    """Independently test reachability and every legal one-edge extension."""
    ids, bits, masks = optional_nodes(oracle, order)
    if (
        paths.shape != (len(order) + 1, len(masks), len(ids) + 1)
        or paths[0, 0, -1] != 0
    ):
        raise ValueError("incorrect ordered DP base case or dimensions")
    reached = (masks[:, None] & bits) != 0
    excess = 0.0
    for p in range(len(order) + 1):
        row = paths[p]
        if (
            not np.array_equal(np.isfinite(row[:, :-1]), reached)
            or not np.array_equal(np.isfinite(row[:, -1]), (masks == 0) | (p > 0))
            or np.any(np.isnan(row))
            or np.any(row < 0)
        ):
            raise ValueError("incorrect prefix reachability")
        # Inspect outgoing transitions by source endpoint. This loop does
        # not use the incoming minima from the solver.
        for j, point in enumerate([*ids, order[p - 1] if p else None]):
            source = masks[np.isfinite(row[:, j])]
            dist = oracle.depot if point is None else oracle.d[point]
            if p < len(order):
                diff = paths[p + 1, source, -1] - row[source, j] - dist[order[p]]
                excess = max(excess, float(diff.max()))
            for k, bit in enumerate(bits):
                prev = source[(source & bit) == 0]
                if prev.size:
                    diff = row[prev | bit, k] - row[prev, j] - dist[ids[k]]
                    excess = max(excess, float(diff.max()))
    if excess > TOL_M:
        raise ValueError("ordered Bellman inequality failed")
    return excess


def opt_extensions(oracle, order):
    """Return witnesses for the best ordered extension and the best superset."""
    ids, bits, masks = optional_nodes(oracle, order)
    paths = ordered_paths(oracle, order)
    violation = check_ordered(oracle, order, paths)
    mandatory = sum(1 << j for j in order)
    sets = mandatory | (
        ((masks[:, None] & bits) != 0) @ (1 << np.asarray(ids, dtype=int))
    )
    unconstrained = oracle.witness(int(sets[oracle.cost[sets].argmin()]))
    if not set(order).issubset(unconstrained["order"]):
        raise ArithmeticError("mandatory stop missing from optimal superset")
    # The oracle rejects ties, so only cruise length changes under reordering.
    free_length = np.min(oracle.path[sets] + oracle.depot, axis=1)
    back = oracle.depot
    p = len(order)
    length = np.min(paths[p] + back[[*ids, order[-1]]], axis=1)
    if not np.all(np.isfinite(length)) or np.any(length < free_length - TOL_M):
        raise ArithmeticError("ordered and free path lengths are inconsistent")
    cfg = oracle.env.cfg
    cost = oracle.cost[sets] + cfg.p_fly / cfg.speed * (length - free_length)
    best = subset = int(cost.argmin())
    reverse = []
    while p or subset:
        endpoints = [*ids, order[p - 1] if p else 0]
        # The depot entry is unreachable for a nonempty optional-only path.
        j = int(np.argmin(paths[p, subset] + back[endpoints]))
        point = endpoints[j]
        reverse.append(point)
        back = oracle.d[point]
        if j == len(ids):
            if not p:
                raise ArithmeticError("unexpected depot")
            p -= 1
        else:
            if not subset & bits[j]:
                raise ArithmeticError("unexpected optional stop")
            subset ^= int(bits[j])
    witness = reverse[::-1]
    if [j for j in witness if j in order] != order or sum(
        1 << j for j in witness
    ) != sets[best]:
        raise ArithmeticError("incorrect extension subsequence or set")
    result = score(oracle.env, oracle.inst, witness)
    check_equal(result["route_length_m"], length[best], TOL_M)
    check_equal(result[W], cost[best])
    return {
        "ordered": {"order": witness, "cost_J": result[W]},
        "superset": unconstrained,
        "superset_count": len(sets),
        "max_bellman_excess_m": violation,
    }


def check_moves(model, trace):
    """Directly score all gaps at every step, including the terminal pass."""
    order = trace["initial_order"].copy()
    previous = model.score(order)[W]
    total = 0
    for edit in [*trace["edits"], None]:
        choices = []
        for sensor in model.lookup.keys() - set(order):
            for gap in range(len(order) + 1):
                full = model.score(order[:gap] + [sensor] + order[gap:])[W]
                choices.append(full)
        total += len(choices)
        best = min(choices, default=previous)
        if edit is None:
            if best < previous - TOL:
                raise ValueError("an improving terminal insertion exists")
            if choices:
                check_equal(trace["next_delta_J"], best - previous)
            elif trace["next_delta_J"] is not None:
                raise ValueError("unexpected residual insertion")
        else:
            node, gap, value = edit
            order.insert(gap, node)
            if not value < previous - TOL:
                raise ValueError("non-improving insertion")
            check_equal(model.score(order)[W], value)
            check_equal(value, best)
            previous = value
    if order != trace["final_order"]:
        raise ValueError("incorrect final order")
    return total


def describe(oracle, model, base, cache):
    order = base["order"]
    key = tuple(order)
    if key not in cache:
        cache[key] = opt_extensions(oracle, order)
    bounds = cache[key]
    trace = model.descend(order)
    check_equal(trace["initial"][W], base["cost_J"])
    costs = np.array(
        [
            trace["final"][W],
            bounds["ordered"]["cost_J"],
            bounds["superset"]["cost_J"],
            oracle.optimum,
        ]
    )
    if costs[0] > base["cost_J"] + TOL_J:
        raise ArithmeticError("insertion raised the cost")
    gaps = costs[:-1] - costs[1:]
    gaps[np.abs(gaps) < TOL_J] = 0.0
    if np.any(gaps < 0):
        raise ArithmeticError("nested optima out of order")
    check_equal(gaps.sum(), costs[0] - oracle.optimum)
    pct = 100 * np.r_[gaps, gaps.sum()] / oracle.optimum
    before = base["gap_pp"]["total"]
    check_equal(before, 100 * (base["cost_J"] - oracle.optimum) / oracle.optimum)
    return {
        **bounds,
        "insertion": trace,
        "gap_pp": {"before": before, **dict(zip(TERMS, pct.tolist(), strict=True))},
    }


def summaries(rows, tests, case):
    result, arrays = {}, {}
    for method in METHODS:
        samples = [run for row in rows for run in row[method]]
        record = result[method] = {
            "runs": len(samples),
            "improved": sum(bool(x["insertion"]["edits"]) for x in samples),
            "edits": sum(len(x["insertion"]["edits"]) for x in samples),
            "optimal": sum(x["gap_pp"]["after"] == 0 for x in samples),
            "largest_excess_m": max(x["max_bellman_excess_m"] for x in samples),
        }
        for key in ("before", *TERMS):
            x = arrays[method, key] = np.array(
                [[row[method][s]["gap_pp"][key] for row in rows] for s in SEEDS]
            )
            values = x.mean(axis=1)
            record[key] = {
                "by_seed": values.tolist(),
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)),
                "positive": int(np.count_nonzero(x > 0)),
            }
    for other in ("kmeans", "grid"):
        before = arrays["aero", "before"] - arrays[other, "before"]
        after = arrays["aero", "after"] - arrays[other, "after"]
        tests[f"{case}_{other}_after"] = contrast(after)
        tests[f"{case}_{other}_change"] = contrast(after - before)
    return result


def calculate(source, *, exhaustive=False, progress=False):
    if (
        source["seeds"] != SEEDS
        or source["starts"] != K
        or source["instances"] != INSTANCES
    ):
        raise ValueError("wrong source experiment")
    env = UAVWSNEnv(EnvConfig())
    cases, summary, tests = {}, {}, {}
    candidates = 0
    for case in CASES:
        n, layout, first = SCENES[case]
        cases[case] = rows = []
        inputs = source["by_layout_then_seed"][case]
        if len(inputs) != INSTANCES:
            raise ValueError("missing layouts")
        for i, old in enumerate(inputs):
            if old["layout_seed"] != first + i or any(
                len(old[m]) != len(SEEDS) for m in METHODS
            ):
                raise ValueError("wrong layout or incomplete seed pairing")
            inst = make_instance(n, env.cfg, seed=first + i, layout=layout)
            oracle, model = Optima(inst, env), InsertionCosts(inst, env)
            check_equal(old["optimum_J"], oracle.optimum)
            row = {"layout_seed": first + i, "optimum_J": oracle.optimum}
            cache = {}
            for method in METHODS:
                row[method] = [
                    describe(oracle, model, base, cache) for base in old[method]
                ]
                if exhaustive:
                    for data in row[method]:
                        candidates += check_moves(model, data["insertion"])
            rows.append(row)
            if progress and (i + 1) % 10 == 0:
                print(case, i + 1, "/", INSTANCES, flush=True)
        summary[case] = summaries(rows, tests, case)
    # This count is a property of the traces even when the optional
    # exhaustive cross-check is omitted. Include each terminal scan.
    candidates_in_traces = sum(
        (SCENES[case][0] - m) * (m + 1)
        for case, rows in cases.items()
        for row in rows
        for name in METHODS
        for trial in row[name]
        for m in range(
            len(trial["insertion"]["initial_order"]),
            len(trial["insertion"]["final_order"]) + 1,
        )
    )
    if exhaustive:
        if candidates != candidates_in_traces:
            raise ArithmeticError("incorrect count of independently scored insertions")
        print("Full simulator checks of candidate insertions:", candidates, flush=True)
    return {
        "seeds": SEEDS,
        "instances_per_case": INSTANCES,
        "candidate_gaps_including_terminal": candidates_in_traces,
        "starts": K,
        "equality_tolerance_J": TOL_J,
        "improvement_threshold_J": TOL,
        "by_layout_then_seed": cases,
        "summary_pp": summary,
        "tests": adjust_family(tests),
    }


def verify(data, source, **kwargs):
    regenerated = calculate(source, **kwargs)
    if regenerated != data:
        raise ValueError("ordered extension evidence does not reproduce")
    return regenerated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--exhaustive",
        action="store_true",
        help="additionally rescore all single insertions in the simulator at every step",
    )
    args = parser.parse_args()
    source = json.loads((RESULTS / "wasa_exact_gaps.json").read_text())
    opts = dict(exhaustive=args.exhaustive, progress=True)
    if args.verify:
        verify(json.loads(OUT.read_text()), source, **opts)
    else:
        atomic_json(OUT, calculate(source, **opts))
    print("All insertion traces, ordered extensions and superset optima checked.")


if __name__ == "__main__":
    main()
