"""Reject omissions from an exported snapshot even after results are appended."""

import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import checkpoint_refits as progress


class ProgressTests(unittest.TestCase):
    def test_every_model_and_reference_must_be_present(self):
        inputs = progress.required_inputs(4)
        files = inputs["inputs"]
        models = [name for name in files if name.endswith(".pt")]
        self.assertEqual(len(models), len(progress.METHODS) * len(progress.SEEDS))
        progress.check_sources(inputs)
        for name in (*models, progress.PLAN, "results/wasa_disjoint.json", "insertion.py"):
            with self.subTest(missing=name):
                broken = copy.deepcopy(inputs)
                del broken["inputs"][name]
                with self.assertRaises(ValueError):
                    progress.check_sources(broken, historical=True)

    def test_full_snapshot_prefix_including_status_routes_and_metadata(self):
        width = len(progress.METHODS) * len(progress.CASES) * len(progress.SEEDS)
        latest = {
            "status": progress.STATUS,
            "inputs": {"workers": 4},
            "complete_layouts_per_case": 2,
            "complete_evaluations": 2 * width,
            "blocks": [{"tour": [1, 3, 2]}, {"tour": [4, 0]}],
        }
        early = {
            **latest,
            "complete_layouts_per_case": 1,
            "complete_evaluations": width,
            "blocks": latest["blocks"][:1],
        }
        progress.check_prefix(early, latest, 1)
        for diff in (
            {"status": "final"},
            {"inputs": {}},
            {"complete_evaluations": width - 1},
            {"blocks": [{"tour": [3, 1, 2]}]},
        ):
            with self.assertRaises(ValueError):
                progress.check_prefix({**early, **diff}, latest, 1)
        for count in (0, 2, 3):
            with self.assertRaises(ValueError):
                progress.check_prefix(early, latest, count)

    def test_append_only_exception_is_limited_to_final_comparison(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            plan = folder / progress.PLAN
            plan.parent.mkdir()
            original = b"Original analysis design\n\n"
            plan.write_bytes(original)

            def current(workers):
                return {
                    "workers": workers,
                    "inputs": {
                        progress.PLAN: hashlib.sha256(plan.read_bytes()).hexdigest(),
                        "model.py": "fixed",
                    },
                }

            before = current(4)
            with (
                patch.object(progress, "ROOT", folder),
                patch.object(progress, "required_inputs", current),
            ):
                progress.check_sources(before)
                plan.write_bytes(original + b"## Results\n\nFull analysis.\n")
                with self.assertRaises(ValueError):
                    progress.check_sources(before)
                progress.check_sources(before, historical=True)
                bad = copy.deepcopy(before)
                bad["inputs"]["model.py"] = "changed"
                with self.assertRaises(ValueError):
                    progress.check_sources(bad, historical=True)
                for content in (
                    b"Revised design\n\n## Results\n",
                    original + b"## Unrelated edits\n",
                    original.rstrip() + b"\n## Results\n",
                ):
                    plan.write_bytes(content)
                    with self.assertRaises(ValueError):
                        progress.check_sources(before, historical=True)


if __name__ == "__main__":
    unittest.main()
