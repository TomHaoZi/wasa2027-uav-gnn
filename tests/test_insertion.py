"""Check every candidate and tour gap against the original simulator."""

import unittest

import numpy as np

from env import EnvConfig, UAVWSNEnv, make_instance
from insertion import TOL, InsertionCosts, W


class InsertionTests(unittest.TestCase):
    def compare(self, model, tour):
        before = model.score(tour)[W]
        ids, changes = model.changes(tour)
        self.assertEqual(changes.shape, (model.inst.alive.sum() - len(tour), len(tour) + 1))
        for k, node in enumerate(ids):
            self.assertNotIn(node, tour)
            self.assertTrue(model.inst.alive[node])
            for pos in range(len(tour) + 1):
                after = model.score(tour[:pos] + [node] + tour[pos:])[W]
                self.assertAlmostEqual(changes[k, pos], after - before, places=7)

    def test_heterogeneous_radio_and_failures(self):
        cfg = EnvConfig(g2g_range=1600, e_rx_circuit=85e-9, w_wsn=40)
        for seed in range(5):
            inst = make_instance(12, cfg, seed=seed, fail_ratio=0.25)
            inst.depot = np.array([40.0, 620.0])
            ids = np.flatnonzero(inst.alive).tolist()
            model = InsertionCosts(inst, UAVWSNEnv(cfg))
            for tour in (ids[:1], ids[::3], ids[::-2], ids):
                self.compare(model, tour)
            self.assertIsNone(model.best(ids))
            result = model.descend(ids[:2])
            self.assertTrue(result["edits"])
            self.assertLess(result["final"][W], result["initial"][W])
            self.assertTrue(result["next_delta_J"] is None or result["next_delta_J"] >= -TOL)
            self.compare(model, result["final_order"])

    def test_ties_respect_ch_order(self):
        cfg = EnvConfig()
        inst = make_instance(6, cfg, seed=5)
        inst.pos[:] = [[100, 100], [200, 100], [100, 200], [200, 200], [150, 150], [100, 150]]
        inst.res_energy[:] = [0.5, 0.9, 0.4, 0.55, 0.95, 0.4]
        model = InsertionCosts(inst, UAVWSNEnv(cfg))
        for tour in ([0], [1, 0], [0, 1], [2, 3, 1]):
            self.compare(model, tour)

    def test_invalid_inputs(self):
        cfg = EnvConfig(g2g_range=1)
        model = InsertionCosts(make_instance(5, cfg, seed=15), UAVWSNEnv(cfg))
        for tour in ([], [0], [1, 1], [0, -1], [0, 10]):
            with self.assertRaises(ValueError):
                model.changes(tour)


if __name__ == "__main__":
    unittest.main()
