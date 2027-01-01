"""Check deletion at the level of complete randomized units."""

import json
import unittest

import numpy as np

from analyze_replication import sensitivity_checks
from paired_stats import PairedEstimate, adjust_family, contrast
from split_sensitivity import analyze, excluded


class ExclusionTests(unittest.TestCase):
    def test_copy_and_restrict_complete_blocks(self):
        x = np.arange(250, dtype=float).reshape(5, 50)
        original = contrast(x)
        ref = np.delete(x, [3, 47], axis=1)
        x[:] = 0
        selected = original.omit_layouts([3, 47])
        self.assertEqual(len(json.loads(json.dumps(original))["by_seed"]), 5)
        self.assertEqual(selected["n"], 48)
        self.assertEqual(selected["by_seed"], ref.mean(axis=1).tolist())
        self.assertEqual(selected.layout_differences(), ref.mean(axis=0).tolist())
        for indices in ([0, 0], [50], [-1], [1.75], range(50)):
            with self.assertRaises(ValueError):
                original.omit_layouts(indices)
        with self.assertRaises(ValueError):
            contrast(ref)  # restricted sizes are never ordinary full runs

    def test_empty_exclusion_preserves_exact_floating_point_summaries(self):
        raw = np.random.default_rng(17).normal(size=(5, 50))
        for data in (raw, np.asfortranarray(raw)):
            original = contrast(data)
            self.assertEqual(original, original.omit_layouts([]))

    def test_streams_and_pairs(self):
        counts = {
            "uniform100": 50,
            "uniform300": 50,
            "insertion": 50,
            "heldout_clustered": 50,
            "heldout_uniform": 50,
            "cloud": 100,
            "cloud_disjoint": 100,
        }
        audit = {
            "layout_streams": {k: [None, None, None, n] for k, n in counts.items()},
            "exclude_indices": {
                "uniform100": [2, 10],
                "urban_scene": [10, 12],
                "mid_mask": [0],
                "uniform300": [5, 35],
                "insertion": [1, 49],
                "heldout_uniform": [2],
                "heldout_clustered": [11],
                "cloud": [1, 2, 3, 99],
            },
        }
        for name, key, n, omit in (
            ("urban", "km_joint_J", 50, [2, 10, 12]),
            ("grid_transfer", "urban", 50, [2, 10, 12]),
            ("shifts", "mid", 50, [0, 2, 10]),
            ("fleet_grid", "300_2_makespan_s", 30, [5]),
            ("factorial", "100_marginal_pointer", 50, [2, 10]),
            ("operators", "uniform_plus_swap", 50, [2, 10]),
            ("heldout", "interaction_grid", 50, [2, 11]),
            ("population", "corner", 50, [0, 1, 49]),
            ("stop_time", "2s_interaction", 50, [1, 49]),
            ("refit500", "AeroGraph_vs_grid_initial", 50, [1, 49]),
            ("concentration_disjoint", "center", 50, []),
        ):
            with self.subTest(family=name, key=key):
                self.assertEqual(excluded(name, key, n, audit), omit)
        with self.assertRaises(ValueError):
            excluded("unknown", "km", 50, audit)
        with self.assertRaises(ValueError):
            excluded("population", "corner", 20, audit)

    def test_decision_and_mean_can_change(self):
        x = np.column_stack((np.full(5, -100), np.ones((5, 19))))
        # Use a second untouched family to check study-wide adjustments.
        tests = {
            "lifetime": adjust_family({"metric": contrast(x)}),
            "control": adjust_family({"uniform100": contrast(np.ones((5, 50)))}),
        }
        stats = {"tests": tests, "sensitivity_checks": sensitivity_checks(tests)}
        split = {
            "cross_size": {
                "distinct_generator_seeds": 1,
                "layout_streams": {
                    "lifetime": [100, "uniform", 0, 20],
                    "uniform100": [100, "uniform", 20, 50],
                },
                "exclude_indices": {"lifetime": [0]},
            }
        }
        filtered = analyze(stats, split)
        self.assertEqual(filtered["summary"]["affected_contrasts"], 1)
        self.assertEqual(filtered["changes"]["direction"], ["lifetime/metric"])
        kept = filtered["tests"]["lifetime"]["metric"]
        self.assertEqual(kept["by_seed"], [1.0] * 5)
        self.assertEqual(kept["p_exact"], 2 / 2**19)
        self.assertEqual(kept["sign_p_holm_all"], 2 / 2**19)
        self.assertIsInstance(kept, PairedEstimate)
        self.assertEqual(tests["lifetime"]["metric"]["n"], 20)
        with self.assertRaises(TypeError):
            analyze(json.loads(json.dumps(stats)), split)


if __name__ == "__main__":
    unittest.main()
