"""Analytic witnesses and invariances for the joint obstacle check."""

import math
import unittest

import numpy as np

from audit_urban import compare_legs, triangle, verify_tour
from disk_routes import TangentRouteEnv, disk_distances
from env import EnvConfig, make_instance
from realistic_env import RealisticChannelNFZConfig, RealisticUAVWSNEnv


class UrbanAuditTests(unittest.TestCase):
    def test_additive_estimate_can_exceed_a_two_leg_path(self):
        # Two disks with a common tangent. The middle stop lies on the tangent.
        points = np.array([[-4.0, 0.0], [0.0, 1.0], [4.0, 0.0]])
        scene = {
            "nfz_centers": np.array([[-2.0, 0.0], [2.0, 0.0]]),
            "hover_pos": points[1:],
            "r_eff": 1.0,
        }
        cfg = EnvConfig()
        rcfg = RealisticChannelNFZConfig(n_nfz=2, r_nfz=1.0, nfz_buffer=0.0)
        proxy = RealisticUAVWSNEnv(cfg, rcfg, scene)
        joint = TangentRouteEnv(cfg, rcfg, scene, points[0])
        summary = compare_legs(points, proxy, joint)
        expected = 4 + 2 * math.sqrt(3) + math.pi / 3
        self.assertEqual(summary["legs"], 3)
        self.assertEqual(summary["over_1cm"], 1)
        self.assertAlmostEqual(summary["worst"]["joint_m"], expected)
        self.assertGreater(summary["additive_triangle"]["excess_m"], 0.1)
        self.assertLess(summary["joint_triangle"]["excess_m"], 1e-10)
        self.assertEqual(summary["worst"]["waypoints"], [0, 2])

    def test_invariance_to_coordinate_transform_and_reindexing(self):
        pts = np.array([[-3.0, 0.0], [7.0, 4.0], [2.0, 5.0], [-1.0, 0.0]])
        ctr = np.array([[0.0, 0.0], [2.3, 0.6], [4.5, 2.0]])
        d = disk_distances(pts, ctr, 1.0)
        order = [2, 1, 3, 0]
        rotation = np.array([[0.6, -0.8], [0.8, 0.6]])

        def transform(matrix):
            return 92 * (matrix @ rotation) + [500.0, 400.0]

        observed = disk_distances(transform(pts[order]), transform(ctr[::-1]), 92.0)
        np.testing.assert_allclose(observed, 92 * d[np.ix_(order, order)], atol=1e-6, rtol=1e-9)
        self.assertLessEqual(triangle(observed)["excess_m"], 1e-6)

    def test_duplicates_cannot_disappear_in_recorded_tours(self):
        cfg = EnvConfig()
        inst = make_instance(3, cfg, seed=0)
        scene = {
            "nfz_centers": np.empty((0, 2)),
            "hover_pos": inst.pos,
            "r_eff": 92.0,
            "eff_standoff": np.zeros(3),
            "a2g_rate_bps": np.full(3, 5e6),
        }
        joint = TangentRouteEnv(cfg, RealisticChannelNFZConfig(n_nfz=0), scene, inst.depot)
        self.assertEqual(verify_tour(inst, joint, [0, 1, 2])["n_ch"], 3)
        for bad in ([], [0, 0, 1, 2], [0, 3], [0, False], [-1, 1, 2]):
            with self.subTest(order=bad), self.assertRaises(ValueError):
                verify_tour(inst, joint, bad)


if __name__ == "__main__":
    unittest.main()
