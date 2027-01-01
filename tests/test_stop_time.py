"""Independent full rescoring checks of delayed hover before each upload."""

import hashlib
import json
import statistics
import unittest
from itertools import pairwise

import numpy as np

from env import EnvConfig, UAVWSNEnv, make_instance
from insertion import InsertionCosts, W, TOL
from run_stop_time import OUT, SOURCE, SECONDS, evaluate, optimize, prefix, setup_cost


def exhaustive(model, start, delay):
    """Enumerate every candidate and position using the physical simulator."""

    def score(order):
        m = model.env.evaluate(model.inst, order)
        assert m["collection_ratio"] == 1
        return m[W] + m["n_ch"] * model.env.cfg.p_hover * delay

    order = list(start)
    while True:
        moves = []
        for node in model.ids.tolist():
            if node in order:
                continue
            for gap in range(len(order) + 1):
                updated = order[:gap] + [node] + order[gap:]
                moves.append((score(updated), node, gap))
        if not moves:
            break
        best, node, gap = min(moves)
        if best - score(order) >= -TOL:
            break
        order.insert(gap, node)
    return order, score(order)


class StopTimeTests(unittest.TestCase):
    def setUp(self):
        self.env = UAVWSNEnv(EnvConfig(g2g_range=1800))

    def test_delayed_descent_matches_full_cost_enumeration(self):
        for seed in range(5):
            model = InsertionCosts(make_instance(9, self.env.cfg, seed=seed), self.env)
            start = [0, 1]
            trace = model.descend(start)
            counts = []
            for seconds in SECONDS:
                with self.subTest(seed=seed, seconds=seconds):
                    result = evaluate(model, trace, seconds, search=True)
                    order, cost = exhaustive(model, start, seconds)
                    self.assertEqual(order, optimize(model, start, seconds)[0])
                    self.assertAlmostEqual(result["final_J"], cost, places=7)
                    self.assertAlmostEqual(
                        result["initial_J"] - trace["initial"][W],
                        len(start) * seconds * self.env.cfg.p_hover,
                        places=7,
                    )
                    counts.append(result["accepted"])
            self.assertEqual(counts, sorted(counts, reverse=True))

    def test_stops_at_first_insufficient_saving(self):
        trace = {
            "initial_order": [0],
            "initial": {W: 100},
            "edits": [[1, 1, 90], [3, 0, 89], [2, 0, 40]],
        }
        self.assertEqual(prefix(trace, 2), ([0, 1], 90))
        self.assertEqual(prefix(trace, 10), ([0], 100))
        self.assertEqual(prefix(trace, 1 - TOL / 2), ([0, 1], 90))
        self.assertEqual(prefix(trace, 1 - 2 * TOL), ([2, 3, 0, 1], 40))

    def test_stored_prefix_costs_and_gap_interactions(self):
        # Use full cumulative costs and no marginal-search or statistics code.
        data = json.loads(OUT.read_text())
        raw = SOURCE.read_bytes()
        self.assertEqual(data["source_sha256"], hashlib.sha256(raw).hexdigest())
        old = json.loads(raw)["by_seed_and_instance"]
        self.assertEqual(data["seeds"], list(range(5)))
        self.assertEqual(data["setup_seconds"], [0, 0.5, 1, 2, 5])
        self.assertEqual(len(data["tests"]), 16)
        hover = self.env.cfg.p_hover
        self.assertEqual(hover, data["hover_W"])
        self.assertEqual(len(data["by_seed_and_instance"]), 5)
        for seconds in data["setup_seconds"]:
            gaps = {"initial": [], "final": []}
            for seed, series in enumerate(data["by_seed_and_instance"]):
                self.assertEqual(len(series), 50)
                for i, case in enumerate(series):
                    self.assertEqual((case["seed"], case["instance"]), (seed, 180000 + i))
                    for name in ("aero", "grid"):
                        trace = old[seed][i][name]
                        row = case[name][str(seconds)]
                        n = len(trace["initial_order"])
                        bare = [trace["initial"][W]] + [m[2] for m in trace["edits"]]
                        cost = [v + hover * seconds * (n + k) for k, v in enumerate(bare)]
                        stop = next(
                            (k for k, (a, b) in enumerate(pairwise(cost)) if b >= a - TOL),
                            len(cost) - 1,
                        )
                        self.assertEqual((row["accepted"], row["final_heads"]), (stop, n + stop))
                        self.assertAlmostEqual(row["initial_J"], cost[0], places=7)
                        self.assertAlmostEqual(row["final_J"], cost[stop], places=7)
                        if stop + 1 < len(cost):
                            self.assertAlmostEqual(
                                row["next_delta_J"], cost[stop + 1] - cost[stop], places=7
                            )
                    for key, values in gaps.items():
                        values.append(
                            case["aero"][str(seconds)][key + "_J"]
                            - case["grid"][str(seconds)][key + "_J"]
                        )
            before, after = (statistics.mean(gaps[phase]) for phase in ("initial", "final"))
            self.assertAlmostEqual(
                data["summary"][str(seconds)]["gap_reduction_pct"],
                100 * (1 - after / before),
            )
            change = after - before
            if seconds == 0:
                reference = change
                continue
            values = (before, after, change, change - reference)
            for label, mean in zip(
                ("initial", "final", "change", "interaction"), values, strict=True
            ):
                estimate = data["tests"][f"{seconds}s_{label}"]
                self.assertAlmostEqual(estimate["mean"], mean)
                self.assertEqual((estimate["n"], estimate["family_size"]), (50, 16))

    def test_no_candidate_left(self):
        model = InsertionCosts(make_instance(2, self.env.cfg, seed=7), self.env)
        row = evaluate(model, model.descend([1, 0]), 1, search=True)
        self.assertIsNone(row["next_delta_J"])
        self.assertEqual(row["initial_J"], row["final_J"])
        self.assertEqual(row["accepted"], 0)

    def test_negative_or_nonfinite_time_and_corrupt_prefix_fail(self):
        model = InsertionCosts(make_instance(4, self.env.cfg, seed=8), self.env)
        for value in (-1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                setup_cost(model, value)
        trace = {"initial_order": [0], "initial": {W: 10}, "edits": [[0, 0, 5]]}
        with self.assertRaises(ValueError):
            prefix(trace, 1)


if __name__ == "__main__":
    unittest.main()
