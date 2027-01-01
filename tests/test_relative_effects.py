"""Test relative effects without fitting policies or simulating flights."""

from unittest import TestCase

import numpy as np

from relative_effects import summarize


class RelativeEffectTests(TestCase):
    def test_identical_column_draws_preserve_exact_ratio_without_clipping(self):
        base = np.arange(1, 31).reshape(5, 6)
        row = summarize(2 * base, base, draws=500)
        self.assertEqual(row["ci95_pct"], [200, 200])
        self.assertEqual(row["omit_seed_pct"], [200] * 5)
        self.assertEqual(row["nonpositive_denominator_draws"], 0)

    def test_ratio_of_means_and_seed_omissions(self):
        base = np.tile([2.0, 3.0, 10.0], (5, 1))
        difference = np.tile(np.arange(1, 6)[:, None], (1, 3))
        row = summarize(difference, base, draws=300)
        self.assertEqual(row["effect_pct"], 60)
        self.assertNotAlmostEqual(row["effect_pct"], 100 * np.mean(difference / base))
        self.assertEqual(row["omit_seed_pct"], [70, 65, 60, 55, 50])
        self.assertEqual(row["omit_seed_range_pct"], [50, 70])

    def test_percentile_interval_matches_direct_resampling_of_full_pairs(self):
        ratio_inputs = np.random.default_rng(21).normal(size=(2, 5, 7))
        ratio_inputs[1] += 5
        row = summarize(*ratio_inputs, draws=200, seed=31)
        rng = np.random.default_rng(31)
        pct = []
        for _ in range(200):
            ids = rng.choice(7, size=7, replace=True)
            x, y = np.take(ratio_inputs, ids, axis=2)
            pct.append(100 * x.sum() / y.sum())
        np.testing.assert_allclose(row["ci95_pct"], np.percentile(pct, [2.5, 97.5]))

    def test_unstable_denominator_is_not_discarded(self):
        ones = np.ones((5, 2))
        bad = summarize(ones, -ones, draws=400)
        self.assertIsNone(bad["effect_pct"])
        self.assertIsNone(bad["omit_seed_range_pct"])
        self.assertEqual(bad["nonpositive_denominator_draws"], 400)
        mixed = summarize(ones, ones * [-1, 3], draws=400)
        self.assertEqual(mixed["effect_pct"], 100)
        self.assertGreater(mixed["nonpositive_denominator_draws"], 0)
        self.assertLess(mixed["nonpositive_denominator_draws"], 400)
        self.assertIsNone(mixed["ci95_pct"])
        one_seed = np.zeros_like(ones)
        one_seed[1] = 1
        self.assertIsNone(summarize(ones, one_seed, draws=50)["omit_seed_range_pct"])

    def test_missing_rows_or_unpaired_layouts(self):
        good = np.ones((5, 3))
        for bad in (good[:-1], good.T, good[:, 1:], good * np.nan):
            with self.assertRaises(ValueError):
                summarize(good, bad)
