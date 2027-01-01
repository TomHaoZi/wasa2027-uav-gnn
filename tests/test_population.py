"""Independent geometry and quadrature checks for the first-decision reference."""

import math
import unittest

import numpy as np
import torch
from scipy.integrate import quad

from env import EnvConfig, make_instance
from model import AeroGraphPolicy, build_dynamic_features, collate_instances
from run_population import CPU, actual_messages, corner_integrals, population_nodes, targets


class PopulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_corner_geometry_against_cartesian_integral(self):
        # Independent of the polar decomposition used in the reference.
        for x, y in ((0, 0), (0, 1), (0.2, 0.1), (0.35, 0.8), (0.6, 0.8)):

            def band(z, moment, y=y):
                hi = math.sqrt(max(0.0, 1 - z * z))
                lo = max(-hi, -y)
                if not moment:
                    return hi - lo
                return quad(lambda t: math.hypot(t, z), lo, hi, epsabs=1e-10)[0]

            for k, reference in enumerate(corner_integrals(x, y)):
                knots = [0, math.sqrt(1 - y * y)]
                numeric = quad(band, -x, 1, args=(k,), points=knots, epsabs=1e-9)[0]
                self.assertAlmostEqual(float(reference), numeric, places=7)
        with self.assertRaises(ValueError):
            corner_integrals(0.85, 0.85)

    def test_mass_and_moments(self):
        config = EnvConfig()
        weight = (config.g2g_range / (config.area - 20)) ** 2 * np.pi
        for loc, rx in (("center", 500), ("corner", 10)):
            features, weights = population_nodes(loc, config, (16, 16, 6, 6))
            self.assertAlmostEqual(float(weights.sum()), 1.0, places=12)
            self.assertTrue(torch.all(weights > 0))
            self.assertAlmostEqual(float(weights @ features[:, 14]), 2 / 3, places=12)
            self.assertAlmostEqual(float(weights @ features[:, 15]), 0.7, places=12)
            norms = torch.linalg.vector_norm(features[:, :2] * config.area - rx, dim=1)
            integral = (2 - 5 / math.e) / (1 - 2 / math.e)
            self.assertAlmostEqual(float(weights @ norms) / config.g2g_range, integral, places=12)
            self.assertTrue(torch.allclose(features[:, 9] * weight, features[:, 10]))
            if loc == "center":
                self.assertTrue(torch.all(features[:, 9] == 1))
                self.assertTrue(torch.all(features[:, 11] == 2 / 3))
            else:
                self.assertTrue(torch.all(features[:, 9] > 0.25))
                self.assertTrue(torch.all(features[:, 9] < 1))
        with self.assertRaises(ValueError):
            population_nodes("center", EnvConfig(g2g_range=300), (4, 4, 2, 2))

    def test_projection_order_and_precision(self):
        torch.manual_seed(7)
        model = AeroGraphPolicy().eval()
        cfg = EnvConfig()
        order = (4, 4, 2, 2)
        x, w = population_nodes("corner", cfg, order)
        x[:, 13] = math.log(50) / math.log(200)
        result = targets([model], cfg, "corner", order)
        self.assertEqual(model.node_in.weight.dtype, torch.float32)
        with torch.no_grad():
            model.double()
            mapped = model.layers[0].g2g_lin(torch.nn.functional.gelu(model.node_in(x)))
            np.testing.assert_allclose(result["50"][0], (w @ mapped).numpy(), atol=1e-12)

    def test_measured_message_uses_deployed_policy(self):
        torch.manual_seed(17)
        model = AeroGraphPolicy().eval()
        cfg = EnvConfig()
        clouds = [make_instance(30, cfg, seed=i) for i in (1, 2, 3)]
        batch = collate_instances(clouds, cfg, CPU)
        node = build_dynamic_features(
            batch, cfg, batch["depot"], batch["alive"], torch.zeros_like(batch["alive"])
        )[0]
        with torch.no_grad():
            z = model.layers[0].g2g_lin(torch.nn.functional.gelu(model.node_in(node)))
            w = batch["edge_w"][:, 0]
            expected = (z * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True).clamp(min=1e-6)
        actual = actual_messages([model], cfg, clouds)
        np.testing.assert_allclose(actual[0], expected.numpy(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
