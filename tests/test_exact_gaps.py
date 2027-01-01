"""Brute force witnesses for the complete stop-count and placement frontier."""

import itertools
import unittest

import numpy as np

from env import EnvConfig, UAVWSNEnv, make_instance
from run_exact_gaps import Optima, check_paths, score


class ExactGapsTests(unittest.TestCase):
    def test_every_restricted_bound_matches_exhaustive_search(self):
        cfg = EnvConfig(g2g_range=500)
        env = UAVWSNEnv(cfg)
        for layout in ("uniform", "clustered"):
            inst = make_instance(5, cfg, seed=701, layout=layout)
            oracle = Optima(inst, env)
            by_set, by_count, tours = {}, {}, []
            for n in range(1, 6):
                for seq in itertools.permutations(range(5), n):
                    row = env.evaluate(inst, list(seq))
                    if row["collection_ratio"] != 1:
                        continue
                    cost = row["weighted_energy_J"]
                    subset = frozenset(seq)
                    by_set[subset] = min(cost, by_set.get(subset, np.inf))
                    by_count[n] = min(cost, by_count.get(n, np.inf))
                    tours.append((list(seq), cost))
            for k in by_count:
                self.assertAlmostEqual(
                    oracle.floor(k), min(v for j, v in by_count.items() if j <= k)
                )
            self.assertEqual(len(by_set), oracle.feasible)
            self.assertEqual(set(by_count), set(oracle.best))
            best = min(by_count.values())
            self.assertAlmostEqual(best, oracle.optimum)
            for order, cost in tours:
                fixed_set = by_set[frozenset(order)]
                fixed_n = by_count[len(order)]
                evidence = oracle.decompose(order)
                self.assertEqual(set(evidence["best_on_set"]["order"]), set(order))
                expected = [cost - fixed_set, fixed_set - fixed_n, fixed_n - best, cost - best]
                np.testing.assert_allclose(
                    list(evidence["gap_pp"].values()),
                    100 * np.array(expected) / best,
                    atol=1e-10,
                    rtol=0,
                )

    def test_count_limit_uses_all_smaller_feasible_counts(self):
        env = UAVWSNEnv(EnvConfig(g2g_range=2000))
        oracle = Optima(make_instance(5, env.cfg, seed=7), env)
        starting = [0, 1, 2, 3, 4]
        cheapest = min(oracle.best.values(), key=lambda row: row["cost_J"])["order"]
        audit = oracle.describe(starting, cheapest)
        self.assertEqual(audit["gap_pp"]["proposal_bound"], 0.0)
        self.assertEqual(audit["gap_pp"]["returned_bound"], 0.0)
        for n, optimum in oracle.best.items():
            order = optimum["order"]
            gaps = oracle.describe(order, order)["gap_pp"]
            self.assertLessEqual(gaps["proposal_bound"], gaps["count"] + 1e-10)
            self.assertAlmostEqual(
                gaps["returned_bound"], 100 * (oracle.floor(n) - oracle.optimum) / oracle.optimum
            )
        with self.assertRaisesRegex(ValueError, "added a stop"):
            oracle.describe([0], starting)

    def test_excessive_potential_breaks_inequality(self):
        env = UAVWSNEnv()
        oracle = Optima(make_instance(4, env.cfg, seed=254), env)
        bad = oracle.path.copy()
        bad[15, 1] += 1
        with self.assertRaisesRegex(ValueError, "Bellman"):
            check_paths(bad, oracle.depot, oracle.d)
        bad[1, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "base cases"):
            check_paths(bad, oracle.depot, oracle.d)

    def test_invalid_or_ambiguous_tours_are_not_silently_repaired(self):
        env = UAVWSNEnv(EnvConfig(g2g_range=1))
        inst = make_instance(3, env.cfg, seed=254)
        oracle = Optima(inst, env)
        self.assertEqual(oracle.feasible, 1)
        for order in ([], [0, 1, 2, 0], [0, 1], [-1, 0, 1, 2], [0, 1, 2, 3]):
            with self.assertRaises(ValueError):
                score(env, inst, order)
        with self.assertRaisesRegex(ValueError, "infeasible"):
            oracle.witness(3)
        inst.pos[:] = [[10, 10], [20, 10], [30, 10]]
        with self.assertRaisesRegex(ValueError, "tie"):
            Optima(inst, env)
        inst.alive[0] = False
        with self.assertRaisesRegex(ValueError, "active"):
            Optima(inst, env)

    def test_single_stop(self):
        env = UAVWSNEnv()
        oracle = Optima(make_instance(1, env.cfg, seed=4), env)
        self.assertEqual(oracle.best[1]["order"], [0])
        self.assertEqual(oracle.decompose([0])["gap_pp"]["total"], 0)


if __name__ == "__main__":
    unittest.main()
