"""Check paper-plot conventions on deliberately nonuniform examples."""

import unittest

import numpy as np

from figure_data import STAGES, J, ablation, lifetime, urban_fleet
from paired_stats import contrast


class FigureDataTests(unittest.TestCase):
    def test_stages_use_greedy_denominator_and_rounds_start_at_one(self):
        scores = {"raw_k1": {J: 1000}}
        checks = {}
        for i, key in enumerate(STAGES, start=1):
            scores[key] = {J: 1000 - 100 * i}
            checks["uniform_" + key] = {"mean": -100}
        stats = {"operators": {"uniform": scores}, "tests": {"operators": checks}}
        trial = {"alive_curve": list(range(100, 60, -1)), "alive_r20": 81, "alive_r30": 71}
        traces = {"summary": {k: trial.copy() for k in ("km", "aero", "aero_raw_score")}}
        data = lifetime(stats, traces)
        self.assertAlmostEqual(data["savings_pct"]["uniform"]["plus_merge"], 30)
        self.assertEqual(data["survival_pct"]["aero"][29], 71)
        traces["summary"]["km"]["alive_r30"] = 70
        with self.assertRaisesRegex(ValueError, "round mismatch"):
            lifetime(stats, traces)

    def test_pooled_rmse_is_root_of_mean_of_squares(self):
        values = [1, 2, 2, 3, 5]
        pooled = float(np.sqrt(np.mean(np.square(values))))
        item = {"rmse": pooled, "rmse_by_seed": values}
        measured = {"summary": {"corner": {"100": item}}}
        stats = {"pooling": {}}
        result = ablation(stats, measured)["first_message"]["corner"]["100"]
        self.assertEqual(result, {"rmse": pooled, "min": 1, "max": 5})
        item["rmse"] = float(np.mean(values))
        with self.assertRaisesRegex(ValueError, "pooled"):
            ablation(stats, measured)

    def test_urban_saving_changes_interval_direction(self):
        # Positive savings on the plotted axis correspond to negative
        # AeroGraph-minus-reference differences in the statistical report.
        trial = np.full((5, 50), 10000)
        fixed = trial + np.arange(250).reshape(5, 50)
        grid = trial - np.arange(250).reshape(5, 50)
        fixed_test = contrast(trial - fixed)
        tests = {
            "urban": {"km16_joint_J": fixed_test},
            "grid_transfer": {"urban": contrast(trial - grid)},
            "fleet_matched": {},
        }
        urban = {"by_seed_and_instance": {"aero_joint_J": trial, "km16_joint_J": fixed}}
        varied = {"by_seed_and_instance": {"urban": {"grid_full_J": grid}}}
        stats = {"tests": tests, "fleet": {}}
        for n in ("200", "300"):
            stats["fleet"][n] = {}
            for m in (2, 3, 4):
                stats["fleet"][n][f"M{m}"] = {
                    "baselines": {"K-means-S8+JPR": {J: 10000, "makespan_s": 80}},
                    "neural": {"AeroGraph": {"s8_jpr": {J: 11000, "makespan_s": 60}}},
                }
                for field, difference in ((J, 1000), ("makespan_s", -20)):
                    tests["fleet_matched"][f"{n}_{m}_{field}"] = {"mean": difference}
        figs = urban_fleet(stats, urban, varied)
        shown = figs["urban_saving_kJ_eq"]
        self.assertGreater(shown["fixed"]["mean"], 0)
        self.assertLess(shown["grid"]["mean"], 0)
        np.testing.assert_allclose(shown["fixed"]["ci95"], -np.array(fixed_test["ci95"])[::-1] / 1000)
        self.assertAlmostEqual(figs["fleet_saving_pct"]["200_2"]["cost"], -10)
        self.assertAlmostEqual(figs["fleet_saving_pct"]["300_4"]["makespan"], 25)


if __name__ == "__main__":
    unittest.main()
