"""Check the independent verification path and rejection of edited results."""

import unittest

import numpy as np

from analyze_replication import sensitivity_checks
from inference_audit import exact_probabilities, verify
from paired_stats import adjust_family, contrast, signed_rank_exact
from split_sensitivity import analyze


class InferenceChecks(unittest.TestCase):
    def test_extreme_probabilities_ties_and_zeros(self):
        for x in ([0], [1, -1], [0.0, 1.0, 1.0, -2.0, 4.0], np.ones(50)):
            self.assertEqual(exact_probabilities(x)["p_exact"], signed_rank_exact(x))
        self.assertEqual(exact_probabilities(np.ones(50))["p_sign"], 2**-49)
        self.assertEqual(exact_probabilities([1e-10, -2, 2])["ties"], 1)
        for x in ([], [np.inf], [np.nan], np.ones(51)):
            with self.assertRaises(ValueError):
                exact_probabilities(x)

    def test_recheck_does_not_accept_small_but_wrong_probabilities(self):
        data = np.random.default_rng(27).uniform(1, 2, (5, 50))
        tests = {"control": adjust_family({"uniform100": contrast(data)})}
        stats = {
            "tests": tests,
            "bootstrap_seed": 1771,
            "bootstrap_draws": 10000,
            "sensitivity_checks": sensitivity_checks(tests),
        }
        splits = {
            "cross_size": {
                "distinct_generator_seeds": 1,
                "layout_streams": {"uniform100": [100, "uniform", 20000, 50]},
                "exclude_indices": {"uniform100": [1]},
            }
        }
        filtered = analyze(stats, splits)
        self.assertEqual(
            verify(stats, filtered)["checked_contrasts"], {"original": 1, "restricted": 1}
        )
        with self.assertRaisesRegex(ValueError, "probability"):
            filtered["tests"]["control"]["uniform100"]["p_exact"] *= 2
            verify(stats, filtered)


if __name__ == "__main__":
    unittest.main()
