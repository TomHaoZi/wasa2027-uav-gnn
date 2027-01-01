"""Independent checks on restart streams, archived orders and pooled inference."""

import unittest
from unittest.mock import patch

import numpy as np

import paired_report
from analyze_replication import sensitivity_checks
from classical_analysis import verify_order
from env import EnvConfig, UAVWSNEnv, make_instance
from paired_stats import adjust_family, contrast, holm
from run_classical import INSTANCES, SEEDS, K, classical_seed, methods
from run_replication import record
from run_search_control import kmeans_search


class ClassicalTests(unittest.TestCase):
    def test_first_restart_matches_search_and_streams_do_not_collide(self):
        used = set()
        with (
            patch("run_search_control.run_baseline") as solver,
            patch("run_search_control.refine_candidate"),
        ):
            solver.return_value = {"weighted_energy_J": 1.0, "order": [0]}
            for s in SEEDS:
                for i in range(INSTANCES):
                    solver.reset_mock()
                    kmeans_search(None, None, s, i)
                    stream = [call.kwargs["seed"] for call in solver.call_args_list]
                    self.assertEqual(len(stream), K)
                    self.assertEqual(len(set(stream)), K)
                    self.assertTrue(used.isdisjoint(stream))
                    used.update(stream)
                    self.assertEqual(classical_seed(s, i), stream[0])
                    if s == 0:
                        self.assertEqual(stream[0], i)
        self.assertEqual(len(used), len(SEEDS) * INSTANCES * K)

    def test_internal_budgets_and_coverage(self):
        self.assertIn("ACO-Joint", methods("uniform500"))
        for case in ("uniform30", "uniform50"):
            self.assertIn("Offline-ILS (Ref.)", methods(case))
        for case in ("uniform100", "clustered50"):
            self.assertNotIn("Offline-ILS (Ref.)", methods(case))

        env = UAVWSNEnv(EnvConfig())
        inst = make_instance(4, env.cfg, seed=73)
        inst.pos[:] = [[50, 50], [600, 40], [910, 900], [100, 100]]
        inst.alive[3] = False
        route = [0, 1, 2]
        sample = {**record(env.evaluate(inst, route)), "order": route}
        verify_order(inst, env, sample)
        for bad in ([], [1, 2], [0, 1, 2, 0], [0, 1, 3], [-1, 0, 2], [4], [0, True, 2]):
            with self.subTest(order=bad), self.assertRaises(ValueError):
                verify_order(inst, env, dict(sample, order=bad))
        for field in ("uav_J", "balanced_node_J", "heads", "length_m", "cost_J"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                verify_order(inst, env, {**sample, field: sample[field] + 1})

    def test_study_wide_correction_includes_nested_contrasts(self):
        # Rank and sign deliberately have different p-values for 'other'.
        def check(values):
            return contrast(np.tile(values, (5, 1)))

        data = {
            "factorial": {"200": adjust_family({"pointer": check(np.ones(20))})},
            "control": adjust_family(
                {
                    "other": check(np.r_[-1, -2, np.arange(3, 21)]),
                    "ties": check(np.zeros(20)),
                }
            ),
        }
        stats = sensitivity_checks(data)
        entries = [data["factorial"]["200"]["pointer"], *data["control"].values()]
        controls = [stats["factorial"]["200_pointer"], *stats["control"].values()]
        self.assertNotEqual(entries[1]["p_exact"], entries[1]["p_sign"])
        for field, label in (("p_exact", "signed_rank"), ("p_sign", "sign")):
            expected = holm({i: row[field] for i, row in enumerate(entries)})
            self.assertEqual(controls[0][label + "_p_holm_all"], 3 * entries[0][field])
            for i, row in enumerate(controls):
                self.assertEqual(row[label + "_p_holm_all"], expected[i])
                self.assertGreaterEqual(row[label + "_p_holm_all"], row[label + "_p_holm"])

        with patch.dict(paired_report.FAMILIES, {k: (k, k) for k in data}, clear=True):
            report = paired_report.render({"tests": data, "sensitivity_checks": stats})
            self.assertIn("All 3 paired contrasts in 2 families", report)
            self.assertEqual(report.count("| Rank all |"), 2)
            self.assertEqual(report.count("200_pointer"), 1)
            for line in report.splitlines():
                if line.startswith("|"):
                    self.assertEqual(line.count("|"), 11)
            del stats["control"]["other"]
            with self.assertRaisesRegex(ValueError, "missing sign"):
                paired_report.render({"tests": data, "sensitivity_checks": stats})


if __name__ == "__main__":
    unittest.main()
