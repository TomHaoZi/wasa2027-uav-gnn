"""Independent checks of paired inference and manuscript generation."""

from __future__ import annotations

import itertools
import unittest

import numpy as np
from scipy.stats import rankdata, wilcoxon

from paired_stats import contrast, holm, paired_wilcoxon, signed_rank_exact
from paper_data import render, sci


class PairedChecks(unittest.TestCase):
    def test_exact_tied_signed_rank_matches_all_signs(self):
        for d in ([2, 2, 0, -1, 4, -1, 3], [1, 1, 1], [1, -1], [0, 0], [2, -5, -2, -3, 7, 0, 0, 6]):
            nz = np.array([x for x in d if x])
            ranks = rankdata(np.abs(nz))
            target = abs(np.sign(nz) @ ranks)
            distribution = [
                abs(np.dot(sign, ranks)) for sign in itertools.product([-1, 1], repeat=len(nz))
            ]
            p = np.mean(np.array(distribution) >= target)
            self.assertAlmostEqual(signed_rank_exact(d), p, places=12)

    def test_exact_untied_matches_scipy(self):
        rng = np.random.default_rng(8831)
        for n in (5, 20, 30, 50):
            d = rng.normal(size=n)
            self.assertAlmostEqual(signed_rank_exact(d), wilcoxon(d, method="exact").pvalue, places=12)
            self.assertEqual(signed_rank_exact(d), signed_rank_exact(-d))
            self.assertEqual(signed_rank_exact(np.ones(n)), 2.0 ** (1 - n))

    def test_pair_unit_is_topology(self):
        delta = np.tile(np.arange(20), (5, 1))
        stats = contrast(delta)
        self.assertEqual(stats["n"], 20)
        self.assertEqual(stats["ties"], 1)
        self.assertEqual(stats["p_exact"], 2.0**-18)
        self.assertEqual(stats["p_sign"], 2.0**-18)
        self.assertEqual(stats["by_seed"], [9.5] * 5)
        with self.assertRaises(ValueError):
            contrast(delta.T)

    def test_treatment_of_invalid_pairs(self):
        for a, b in (([1, 2], [1]), ([], []), ([1, np.inf], [2, 3]), ([[1]], [[2]])):
            with self.assertRaises(ValueError):
                paired_wilcoxon(a, b)
        with self.assertRaises(ValueError):
            signed_rank_exact([np.nan, 2])

    def test_holm_is_monotone_and_capped(self):
        adjusted = holm({"a": 0.05, "b": 0.04, "c": 0.001, "d": 0.8, "e": 0.95})
        self.assertEqual(adjusted, {"c": 0.005, "b": 0.16, "a": 0.16, "d": 1, "e": 1})
        for p in (-1, 1.05, np.nan):
            with self.assertRaises(ValueError):
                holm({"a": p})

    def test_self_contained_tex_refresh(self):
        template = "% BEGIN rows x\nold\n% END rows x\n" + r"\result{P}{1.0\times10^{-2}}"
        refreshed = render(template, {"x": ["new"]}, {"P": {"tex": sci(5e-9)}})
        self.assertIn(r"\result{P}{5.00\times 10^{-9}}", refreshed)
        self.assertNotIn("old", refreshed)
        self.assertEqual(render(refreshed, {"x": ["new"]}, {"P": {"tex": sci(5e-9)}}), refreshed)
        with self.assertRaises(ValueError):
            render(template + template, {"x": []}, {})
        with self.assertRaisesRegex(ValueError, "untagged decimal"):
            render("Reported cost 10.05 kJ", {}, {})


if __name__ == "__main__":
    unittest.main()
