"""Invariants for training identities, paired estimands and deployment streams."""

import unittest

import numpy as np
import torch

from env import EnvConfig, UAVWSNEnv, make_instance
from fit_controls import tensor_digest
from insertion import W
from run_refits import A, G, S, comparisons, design, verify_route


class RefitTests(unittest.TestCase):
    def test_digest_distinguishes_shape_names_values_and_precision(self):
        x = torch.tensor([1.0, 2.0])
        y = torch.ones(1)
        ref = tensor_digest({"x": x, "y": y})
        self.assertEqual(ref, tensor_digest({"y": y.clone(), "x": x.clone()}))
        for other in (x[None, :], -x, x.double()):
            self.assertNotEqual(ref, tensor_digest({"x": other, "y": y}))
        self.assertNotEqual(ref, tensor_digest({"a": x, "y": y}))

    def test_shared_sampling_streams(self):
        self.assertEqual(design("clustered", 3, 1), (100, "clustered", 10170001, 11173001))
        self.assertEqual(design("uniform", 4, 49), (100, "uniform", 10160049, 11164049))
        self.assertEqual(design("insertion", 0, 1), (500, "uniform", 180001, 2180001))

    def test_contrasts_have_direction_and_family_boundaries(self):
        base = np.arange(250, dtype=float).reshape(5, 50)

        def setting(a, g, s, fixed, grid):
            return {
                A: base + a,
                G: base + g,
                S: base + s,
                "original": base,
                "fixed": base + fixed,
                "grid": base + grid,
            }

        rows = {
            "uniform": {"initial": setting(3, 6, 7, 5, 3)},
            "clustered": {"initial": setting(7, 8, 9, 5, 4)},
            "insertion": {"initial": setting(20, 35, 30, 0, 10), "final": setting(5, 6, 8, 0, 4)},
        }
        families = comparisons(rows)
        small, large = families["refit100"], families["refit500"]
        self.assertEqual(len(small), 12)
        self.assertEqual(len(large), 15)
        self.assertEqual(small["interaction_fixed"]["mean"], 4)
        self.assertEqual(small["interaction_grid"]["mean"], 3)
        self.assertEqual(small["clustered_" + S]["mean"], -2)
        self.assertEqual(large[G + "_vs_grid_change"]["mean"], -23)
        self.assertEqual(large[A + "_vs_" + G + "_final"]["mean"], -1)
        self.assertEqual(large[A + "_vs_grid_final"]["family_size"], 15)

    def test_rescore_rejects_damaged_observations(self):
        env = UAVWSNEnv(EnvConfig())
        inst = make_instance(4, env.cfg, seed=10)
        order = list(range(4))
        cost = env.evaluate(inst, order)[W]
        original = {"raw_order": order, "raw_J": cost}
        self.assertEqual(verify_route(env, inst, original, "raw"), cost)
        for bad in ({"raw_order": [-1]}, {"raw_order": order + [0]}, {"raw_J": cost - 1}):
            with self.assertRaises(ValueError):
                verify_route(env, inst, {**original, **bad}, "raw")


if __name__ == "__main__":
    unittest.main()
