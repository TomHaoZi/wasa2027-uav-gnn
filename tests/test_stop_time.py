"""Independent full rescoring checks of delayed hover before each upload."""

import unittest

import numpy as np

from env import EnvConfig, UAVWSNEnv, make_instance
from insertion import InsertionCosts, W, TOL
from run_stop_time import SECONDS, evaluate, optimize, prefix, setup_cost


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
