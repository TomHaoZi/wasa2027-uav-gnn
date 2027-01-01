"""The training replay must be isolated from the original weights."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import audit_retraining as audit
import run_paired_ablation as ablation


class RetrainingTests(unittest.TestCase):
    def test_ablation_startup_creates_missing_result_tree(self):
        class ReachedWorkers(Exception):
            pass

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "results"
            weights = output / "checkpoints_paired"
            self.assertFalse(output.exists())
            with (
                patch.object(ablation, "ROOT", output),
                patch.object(ablation, "WEIGHTS", weights),
                patch.object(
                    ablation, "ProcessPoolExecutor", side_effect=ReachedWorkers
                ),
                patch("sys.argv", ["run_paired_ablation.py", "--retrain"]),
                self.assertRaises(ReachedWorkers),
            ):
                ablation.main()
            self.assertTrue(weights.is_dir())
            self.assertEqual(list(weights.iterdir()), [])

    def test_separate_training_programs_and_stage_order(self):
        self.assertTrue(all(Path(f).suffix == ".py" for f in audit.FILES))
        self.assertEqual(audit.STAGES, ("mean", "sum", "uav", "pointer", "refits"))
        for stage in audit.STAGES[:-1]:
            args = audit.arguments(stage, 2)
            self.assertEqual(args[:2], ["run_paired_ablation.py", "--retrain"])
            self.assertEqual(args[args.index("--pooling") + 1], stage)
        self.assertEqual(
            audit.arguments("refits", 2), ["fit_controls.py", "--fit", "--workers", "2"]
        )
        with self.assertRaises(ValueError):
            audit.replay(0)

    def test_hash_compares_numerical_content_without_key_order(self):
        self.assertEqual(
            audit.digest({"b": [], "a": 1}), audit.digest({"a": 1, "b": []})
        )
        self.assertNotEqual(audit.digest([1, 2]), audit.digest([2, 1]))
        with self.assertRaises(ValueError):
            audit.digest({"measurement": float("nan")})

    def test_incomplete_record_cannot_certify_full_retraining(self):
        record = {
            "verified_stages": ["mean"],
            "matches": {"mean": {"fits": 10}},
            "source_sha256": {},
            "complete": False,
        }
        with self.assertRaisesRegex(ValueError, "not finished"):
            audit.verify(record)
        with (
            patch.object(audit, "source_hashes", return_value={}),
            patch.object(audit, "evidence", return_value={"fits": 10}),
        ):
            self.assertEqual(audit.verify(record, partial=True), 10)
            record["matches"]["mean"]["fits"] = 7
            with self.assertRaisesRegex(ValueError, "differs"):
                audit.verify(record, partial=True)
        record["verified_stages"].append("refits")
        with self.assertRaisesRegex(ValueError, "stages"):
            audit.verify(record, partial=True)

    def test_child_starts_in_empty_source_tree_and_cannot_skip_a_stage(self):
        visits = []

        def subprocess(cmd, *, cwd, env, check):
            self.assertTrue(check)
            self.assertNotIn("PYTHONPATH", env)
            self.assertNotEqual(cwd, audit.ROOT)
            self.assertEqual(set(p.name for p in cwd.iterdir()), set(audit.FILES))
            stage = audit.STAGES[len(visits)]
            self.assertEqual(cmd[3:], audit.arguments(stage, 2))
            visits.append(stage)

        with (
            patch.object(audit.subprocess, "run", side_effect=subprocess),
            patch.object(audit, "evidence", return_value={"fits": 1}),
        ):
            record = audit.replay(2)
            self.assertTrue(record["complete"])
            self.assertEqual(audit.verify(record), len(audit.STAGES))
        self.assertEqual(visits, list(audit.STAGES))


if __name__ == "__main__":
    unittest.main()
