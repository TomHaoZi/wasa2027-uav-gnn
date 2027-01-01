"""Separate order, placement and stop-count losses on both small-instance suites.

The verifier is independent of exact_small.exact_cover_tour. See docs/exact_gaps.md
for the comparison protocol and the lower-bound and witness checks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from env import EnvConfig, UAVWSNEnv, make_instance
from experiment_cache import atomic_json
from jpr import run_jpr_pipeline
from paired_stats import adjust_family, contrast
from run_search_control import INSTANCES, SCENES, SEEDS, K, kmeans_search
from run_wasa_v5 import _load_model

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "wasa_exact_gaps.json"
CASES = ("uniform15", "clustered15")
METHODS = ("aero", "kmeans", "grid")
TERMS = ("order", "placement", "count", "total")
BOUNDS = ("proposal_bound", "returned_bound")
TOL_J = 1e-7
TOL_M = 1e-9
W = "weighted_energy_J"


def check_paths(potential, depot, distances):
    """Check every valid Bellman inequality, not only minimizing transitions."""
    bits = 1 << np.arange(len(depot))
    states = np.arange(1 << len(depot))
    selected = (states[:, None] & bits) != 0
    if not np.array_equal(np.isfinite(potential), selected) or not np.array_equal(
        potential[bits, np.arange(len(bits))], depot
    ):
        raise ValueError("invalid path base cases or reachability")
    largest = 0.0
    for i in range(len(depot)):
        source = states[selected[:, i]]
        for j, bit in enumerate(bits):
            if i == j:
                continue
            prev = source[(source & bit) == 0]
            violation = potential[prev | bit, j] - potential[prev, i] - distances[i, j]
            largest = max(largest, float(violation.max()))
    if largest > TOL_M:
        raise ValueError("Bellman inequality failed")
    return largest


class Optima:
    """All nonempty head sets in an all-active, constant-rate deployment."""

    def __init__(self, inst, env):
        self.inst, self.env = inst, env
        cfg = env.cfg
        n = len(inst.pos)
        if not 1 <= n <= 15 or not inst.alive.all():
            raise ValueError("expected 1 to 15 active sensors, with no failures")
        self.d = d = np.linalg.norm(inst.pos[:, None] - inst.pos[None, :], axis=2)
        if np.any(np.diff(np.sort(d, axis=1), axis=1) == 0):
            raise ValueError("a tie could change assignments under reordering")
        self.depot = np.linalg.norm(inst.pos - inst.depot, axis=1)
        bits = 1 << np.arange(n)
        states = np.arange(1 << n)
        sizes = np.bitwise_count(states)
        self.path = path = np.full((len(states), n), np.inf)
        path[bits, np.arange(n)] = self.depot
        for size in range(1, n):
            layer = states[sizes == size]
            for j, bit in enumerate(bits):
                prev = layer[(layer & bit) == 0]
                path[prev | bit, j] = np.min(path[prev] + d[:, j], axis=1)
        self.violation = check_paths(path, self.depot, d)

        # A set covers every sensor iff it intersects each range neighborhood.
        neighbors = (d <= cfg.g2g_range + 1e-9) @ bits
        covers = states[np.all((states[:, None] & neighbors) != 0, axis=1)]
        self.feasible = len(covers)
        self.cost = np.full(len(states), np.inf)
        hover = cfg.p_hover * inst.data.sum() / cfg.a2g_rate_ref
        uplink = cfg.e_tx_circuit + cfg.e_amp_a2g * cfg.height**2
        for start in range(0, len(covers), 1024):
            sets = covers[start : start + 1024]
            heads = (sets[:, None] & bits) != 0
            assigned = np.argmin(np.where(heads[:, None, :], d, np.inf), axis=2)
            loads = np.zeros_like(heads, dtype=float)
            np.add.at(loads, (np.arange(len(sets))[:, None], assigned), inst.data)
            distances = d[np.arange(n), assigned]
            energy = np.where(
                heads,
                (loads - inst.data) * cfg.e_rx_circuit + loads * uplink,
                inst.data * (cfg.e_tx_circuit + cfg.e_amp_g2g * distances**2),
            )
            balanced = (energy / np.maximum(inst.res_energy, 1e-6)).sum(axis=1)
            length = np.min(path[sets] + self.depot, axis=1)
            self.cost[sets] = cfg.p_fly * length / cfg.speed + hover + cfg.w_wsn * balanced
        self.best = {}
        for m in np.unique(sizes[covers]):
            eligible = covers[sizes[covers] == m]
            self.best[int(m)] = self.witness(int(eligible[self.cost[eligible].argmin()]))
        self.optimum = min(entry["cost_J"] for entry in self.best.values())

    def witness(self, mask):
        if not 0 < mask < len(self.cost) or not np.isfinite(self.cost[mask]):
            raise ValueError("infeasible head set")
        cost = self.cost[mask]
        order = []
        back = self.depot
        while mask:
            j = int(np.argmin(self.path[mask] + back))
            order.append(j)
            mask ^= 1 << j
            back = self.d[j]
        measured = score(self.env, self.inst, order)[W]
        check_equal(measured, cost)
        return {"order": order, "cost_J": measured}

    def floor(self, cap):
        """Smallest possible cost under a hard upper bound on the stop count."""
        return min(row["cost_J"] for k, row in self.best.items() if k <= cap)

    def describe(self, proposal, returned):
        measured = score(self.env, self.inst, proposal)[W]
        result = self.decompose(returned)
        if len(returned) > len(proposal) or result["cost_J"] > measured:
            raise ValueError("refinement added a stop or raised cost")
        result.update(proposal_order=proposal, proposal_J=measured)
        for key, order in zip(BOUNDS, (proposal, returned), strict=True):
            gap = self.floor(len(order)) - self.optimum
            result["gap_pp"][key] = 0.0 if gap < TOL_J else 100 * gap / self.optimum
        x = result["gap_pp"]
        if not 0 <= x["proposal_bound"] <= x["returned_bound"] <= x["count"] + 1e-10:
            raise ValueError("invalid count bound")
        return result

    def decompose(self, order):
        actual = score(self.env, self.inst, order)[W]
        restricted = self.witness(sum(1 << int(j) for j in order))
        fixed = self.best[len(order)]["cost_J"]
        values = np.array([actual, restricted["cost_J"], fixed, self.optimum])
        delta = values[:-1] - values[1:]
        delta[np.abs(delta) < TOL_J] = 0
        if np.any(delta < 0):
            raise ValueError("negative optimality component")
        check_equal(delta.sum(), actual - self.optimum)
        gaps = 100 * np.append(delta, delta.sum()) / self.optimum
        return {
            "order": order,
            "cost_J": actual,
            "best_on_set": restricted,
            "gap_pp": dict(zip(TERMS, gaps.tolist(), strict=True)),
        }


def check_equal(x, y, tol=TOL_J):
    if not abs(x - y) <= tol:
        raise ValueError(f"expected {y}, found {x}")


def score(env, inst, order):
    if not order or any(type(j) is not int or not 0 <= j < len(inst.pos) for j in order):
        raise ValueError("invalid sensor index")
    measured = env.evaluate(inst, order)
    if measured["n_ch"] != len(order) or measured["collection_ratio"] != 1:
        raise ValueError("not an ordered cover")
    return measured


def recover(models, inst, env, layout, i):
    """Replay the two primary 16-start methods. The grid already stores tours."""
    orders = {"aero": [], "kmeans": []}
    for seed in SEEDS:
        rng = 70000 + seed * 10000 + len(inst.pos) * 17 + (1000 if layout == "clustered" else 0) + i
        run = run_jpr_pipeline(models[seed], inst, env.cfg, env, k=K, rng_seed=rng)
        km = kmeans_search(inst, env, seed, i)
        for method, trial in (("aero", run), ("kmeans", km)):
            orders[method].append(
                (list(map(int, trial["raw_order"])), list(map(int, trial["jpr_order"])))
            )
    return orders


def evaluate_case(name, matched, grid, models=None, saved=None):
    n, layout, first = SCENES[name]
    env = UAVWSNEnv(EnvConfig())
    rows = []
    for i in range(INSTANCES):
        inst = make_instance(n, env.cfg, seed=first + i, layout=layout)
        optimum = Optima(inst, env)
        exact = matched["exact"][i]
        if optimum.feasible != exact["feasible_sets"] or exact["nonempty_sets"] != (1 << n) - 1:
            raise ValueError("wrong number of covers")
        check_equal(optimum.optimum, exact["optimum_J"])
        check_equal(optimum.optimum, score(env, inst, exact["order"])[W])
        if saved is None:
            orders = recover(models, inst, env, layout, i)
        else:
            orders = {
                k: [(r["proposal_order"], r["order"]) for r in saved[i][k]]
                for k in ("aero", "kmeans")
            }
        km_grid = [grid["by_seed_and_instance"][s][i] for s in SEEDS]
        orders["grid"] = [(r["proposal_order"], r["refined_order"]) for r in km_grid]
        if any(len(v) != len(SEEDS) for v in orders.values()):
            raise ValueError("wrong number of tours")
        results = {k: [optimum.describe(*pair) for pair in orders[k]] for k in METHODS}
        for method in ("aero", "kmeans"):
            raw = matched[method]["by_seed_and_instance"]
            for s, result in enumerate(results[method]):
                check_equal(result["proposal_J"], raw["proposal_J"][s][i])
                check_equal(result["cost_J"], raw["refined_J"][s][i])
                m = score(env, inst, result["order"])
                check_equal(m["route_length_m"], raw["length_m"][s][i], TOL_M)
                check_equal(m["n_ch"], raw["heads"][s][i], 0)
        for result, launch in zip(results["grid"], km_grid, strict=True):
            check_equal(result["proposal_J"], min(launch["candidate_costs_J"]))
            check_equal(result["cost_J"], launch["refined_J"])
        rows.append(
            {
                "layout_seed": first + i,
                "feasible_sets": optimum.feasible,
                "optimum_J": optimum.optimum,
                "max_bellman_excess_m": optimum.violation,
                "best_by_count": {str(k): v for k, v in optimum.best.items()},
                **results,
            }
        )
        if saved is None and (i + 1) % 10 == 0:
            print(name, i + 1, "/", INSTANCES, flush=True)
    return rows


def calculate(control, counts, saved=None):
    models = None
    if saved is None:
        torch.set_num_threads(1)
        models = [_load_model("AeroGraph", s, torch.device("cpu")) for s in SEEDS]
    cases, summary, tests, bounds = {}, {}, {}, {}
    for name in CASES:
        matched = control["scenes"][name]
        cases[name] = rows = evaluate_case(
            name, matched, counts["scenes"][name], models, None if saved is None else saved[name]
        )
        summary[name] = {k: {} for k in METHODS}
        for term in (*TERMS, *BOUNDS):
            data = {}
            for method in METHODS:
                data[method] = x = np.array(
                    [[row[method][s]["gap_pp"][term] for row in rows] for s in SEEDS]
                )
                by_seed = x.mean(axis=1)
                summary[name][method][term] = {
                    "by_seed": by_seed.tolist(),
                    "mean": float(by_seed.mean()),
                    "sd": float(by_seed.std(ddof=1)),
                }
                if term in BOUNDS:
                    summary[name][method][term]["positive"] = int(np.count_nonzero(x > 0))
                    summary[name][method][term]["runs"] = x.size
                if term == "total" and method != "grid":
                    check_equal(float(x.mean()), matched[method]["summary"]["gap_pct"], 1e-8)
            family = bounds if term in BOUNDS else tests
            for baseline in ("kmeans", "grid"):
                family[f"{name}_{baseline}_{term}"] = contrast(data["aero"] - data[baseline])
    return {
        "seeds": SEEDS,
        "instances": INSTANCES,
        "starts": K,
        "by_layout_then_seed": cases,
        "summary_pp": summary,
        "tests": adjust_family(tests),
        "bound_tests": adjust_family(bounds),
    }


def verify(doc, control, counts):
    new = calculate(control, counts, doc["by_layout_then_seed"])
    if new != doc:
        raise ValueError("exact gap evidence differs from the recalculation")
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    control, counts = [
        json.loads((RESULTS / f"wasa_{name}.json").read_text())
        for name in ("search_control", "count_control")
    ]
    if args.verify:
        verify(json.loads(OUT.read_text()), control, counts)
    else:
        atomic_json(OUT, calculate(control, counts))
    print("Verified every restricted optimum, fitted tour and paired component.")


if __name__ == "__main__":
    main()
