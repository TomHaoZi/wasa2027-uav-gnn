"""Regression tests for evidence and interrupted evaluations."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from audit_checkpoints import validation_mean
from baselines import run_baseline
from env import EnvConfig, UAVWSNEnv, make_instance
from experiment_cache import atomic_json, prepare
from model import AeroGraphPolicy
from paired_stats import adjust_family, contrast, robustness
from run_concentration import measure, prefix
from run_count_control import counts, solve
from run_shifts import SENSITIVITY, STRESS
from run_shifts import summarize as summarize_shifts


class ReleaseChecks(unittest.TestCase):
    def test_resume_rejects_changed_inputs_but_keeps_completed_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / "block0.json", root / "block1.json"]
            inputs = {"checkpoint": "first"}
            self.assertEqual(prepare(root, paths, inputs, False), [True, True])
            atomic_json(paths[0], [1])
            self.assertEqual(prepare(root, paths, inputs, True), [False, True])
            with self.assertRaises(ValueError):
                prepare(root, paths, {"checkpoint": "different"}, True)
            with self.assertRaises(ValueError):
                atomic_json(paths[0], [float("nan")])
            self.assertEqual(json.loads(paths[0].read_text()), [1])
            self.assertEqual(prepare(root, paths, inputs, False), [True, True])

    def test_seed_sensitivity_and_sign_adjustment(self):
        obs = np.tile(np.array([1, 2, 3, 4, -8.0])[:, None], (1, 20))
        tests = adjust_family({"a": contrast(obs), "b": contrast(np.ones_like(obs))})
        result = robustness({"group": tests})["group"]
        self.assertFalse(result["a"]["stable_direction"])
        self.assertTrue(result["b"]["stable_direction"])
        for k in range(5):
            self.assertAlmostEqual(
                result["a"]["leave_one_seed_out"][k], np.delete(obs, k, 0).mean()
            )
        self.assertEqual(result["b"]["sign_p_holm"], 2.0**-18)

    def test_conditional_message_pairing(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)
        model = AeroGraphPolicy().eval()
        cfg = EnvConfig()
        clouds = [make_instance(40, cfg, seed=i) for i in [8, 9]]
        short = [prefix(c, 15, [10, 10]) for c in clouds]
        self.assertFalse(np.array_equal(short[0].pos[0], clouds[0].pos[0]))
        np.testing.assert_array_equal(short[0].pos[1:], clouds[0].pos[1:15])
        for n in (1, 15, 40):
            first, second = (prefix(c, n, [500, 500]) for c in clouds)
            values, isolated = measure([model], [first, first, first, second, second, first], cfg)
            self.assertEqual(values[0, 0], 0)
            self.assertAlmostEqual(values[0, 1], values[0, 2])
            if n == 1:
                self.assertEqual(isolated, 6)
                np.testing.assert_array_equal(values, 0)
            if n == 40:
                self.assertGreater(values[0, 1], 0)

    def test_diversified_counts_share_first_start_and_preserve_coverage(self):
        for n, layout in [(15, "clustered"), (30, "uniform"), (90, "uniform")]:
            env = UAVWSNEnv(EnvConfig())
            inst = make_instance(n, env.cfg, seed=777, layout=layout)
            choices = counts(n)
            self.assertEqual(choices, choices[:4] * 4)
            self.assertTrue(all(2 <= count <= n for count in choices))
            base = run_baseline("kmeans_repair_tsp", inst, env, seed=4)
            trial = solve(inst, env, 0, 4)
            costs = trial["candidate_costs_J"]
            self.assertEqual(base["weighted_energy_J"], costs[0])
            self.assertEqual(trial["chosen_index"], int(np.argmin(costs)))
            self.assertLessEqual(trial["refined_J"], min(costs))
            for stage, cost in [("proposal", min(costs)), ("refined", trial["refined_J"])]:
                m = env.evaluate(inst, trial[stage + "_order"])
                self.assertEqual(m["weighted_energy_J"], cost)
                self.assertEqual(m["collection_ratio"], 1)

    def test_wind_is_a_scenario_not_a_weight(self):
        # Unit fixtures exercise both weights and nonnumeric scenario names.
        sample = np.ones((5, 50))
        raw = {}
        for case in SENSITIVITY + STRESS:
            if case == "mid":
                raw[case] = dict.fromkeys(
                    (
                        "common_cost_J",
                        "remaining",
                        "failed",
                        "prefix_heads",
                        "aero_single_J",
                        "km_single_J",
                    ),
                    sample,
                )
                continue
            coefficient = {"w25": 25, "w50": 50, "w200": 200}.get(case, 100)
            raw[case] = {}
            for method in ("aero", "km"):
                raw[case][method + "_uav_J"] = sample
                raw[case][method + "_node_J"] = sample
                raw[case][method + "_full_J"] = sample * (1 + coefficient)
        summary, tests = summarize_shifts(raw)
        self.assertEqual(summary["wind"]["aero_full_J"], 101)
        self.assertEqual(tests["wind"]["family_size"], 10)
        self.assertEqual(tests["wind"]["p_holm"], 1)
        raw["wind"]["aero_full_J"] = sample
        with self.assertRaises(AssertionError):
            summarize_shifts(raw)

    def test_validation_shape(self):
        across = {str(n): [float(n)] * 16 for n in (30, 40, 50)}
        self.assertEqual(validation_mean(across), 40)
        across["30"][0] = float("inf")
        with self.assertRaises(ValueError):
            validation_mean(across)


if __name__ == "__main__":
    unittest.main()
