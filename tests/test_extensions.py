"""Independent brute-force checks for the ordered extension dynamic program."""

import itertools
import unittest

import numpy as np

from env import EnvConfig, UAVWSNEnv, make_instance
from insertion import InsertionCosts, W
from run_exact_gaps import Optima
from run_extensions import (
    TERMS,
    check_moves,
    check_ordered,
    describe,
    opt_extensions,
    ordered_paths,
)


class ExtensionTests(unittest.TestCase):
    def test_all_returned_tours_against_all_permutations(self):
        # Every ordered nonempty subset is a valid input: compare all mandatory
        # prefixes, both reversals, every possible optional size and both laws.
        env = UAVWSNEnv(EnvConfig(g2g_range=2000))
        for layout in ("uniform", "clustered"):
            inst = make_instance(5, env.cfg, seed=379, layout=layout)
            inst.depot[:] = [178, 404]
            oracle, model = Optima(inst, env), InsertionCosts(inst, env)
            scores = {
                seq: env.evaluate(inst, list(seq))[W]
                for k in range(1, 6)
                for seq in itertools.permutations(range(5), k)
            }
            for seq, before in scores.items():
                order = list(seq)
                supersets = {t: v for t, v in scores.items() if set(seq) <= set(t)}
                extensions = {
                    t: v
                    for t, v in supersets.items()
                    if tuple(j for j in t if j in seq) == seq
                }
                data = describe(oracle, model, oracle.decompose(order), {})
                self.assertAlmostEqual(
                    data["ordered"]["cost_J"], min(extensions.values())
                )
                self.assertAlmostEqual(
                    data["superset"]["cost_J"], min(supersets.values())
                )
                self.assertEqual(data["superset_count"], 1 << (5 - len(order)))
                trace = data["insertion"]
                self.assertIn(tuple(trace["final_order"]), extensions)
                self.assertEqual(trace["initial"][W], before)
                costs = [
                    trace["final"][W],
                    min(extensions.values()),
                    min(supersets.values()),
                    min(scores.values()),
                ]
                expected = -np.diff(costs)
                np.testing.assert_allclose(
                    [data["gap_pp"][k] for k in TERMS],
                    np.r_[expected, expected.sum()] * 100 / min(scores.values()),
                    rtol=0,
                    atol=1e-10,
                )

    def test_bellman_and_reachability_failures(self):
        env = UAVWSNEnv(EnvConfig(g2g_range=2000))
        oracle = Optima(make_instance(5, env.cfg, seed=875), env)
        order = [3, 1]
        valid = ordered_paths(oracle, order)
        for index in ((1, 0, -1), (2, 7, 0), (0, 1, 0)):
            bad = valid.copy()
            bad[index] += 1
            with self.assertRaisesRegex(ValueError, "Bellman"):
                check_ordered(oracle, order, bad)
        for index in ((0, 0, 0), (0, 4, -1), (2, 0, 2)):
            bad = valid.copy()
            bad[index] = 3
            with self.assertRaisesRegex(ValueError, "reachability"):
                check_ordered(oracle, order, bad)

    def test_validate_all_single_insertion_choices(self):
        env = UAVWSNEnv(EnvConfig(g2g_range=2000))
        inst = make_instance(7, env.cfg, seed=52)
        model = InsertionCosts(inst, env)
        trace = model.descend([3])
        self.assertTrue(trace["edits"])
        self.assertGreaterEqual(check_moves(model, trace), 12)
        trace["edits"][0][2] -= 1
        with self.assertRaises(ValueError):
            check_moves(model, trace)

    def test_no_spare_heads_and_invalid_inputs(self):
        env = UAVWSNEnv(EnvConfig(g2g_range=1))
        single = Optima(make_instance(1, env.cfg, seed=54), env)
        self.assertEqual(opt_extensions(single, [0])["ordered"]["order"], [0])
        oracle = Optima(make_instance(4, env.cfg, seed=53), env)
        for order in ([], [0, 2], [3, 1, 1], [0, 1, 2, 3, -1], [1, 4]):
            with self.assertRaises(ValueError):
                opt_extensions(oracle, order)


if __name__ == "__main__":
    unittest.main()
