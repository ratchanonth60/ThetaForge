import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.ring_eval import auc, decide, degrees, evaluate, near, ring_group, view, wilson


class RingEvalTest(unittest.TestCase):
    def test_catalogue_types(self):
        for outer, inner, want in [
            ("(R)", "(s)", "ring"), ("(R1)", "", "ring"), ("(RP)", "(r)", "ring"), ("", "(r,bl)", "ring"),
            ("(RP)", "(s)", "pseudoring"), ("(R1R2P)", "", "pseudoring"), ("", "(_rs)", "pseudoring"),
            ("(RL)", "(l)", None), ("", "(rl)", None), ("(R:)", "", None), ("(RP:)", "", None), ("", "(s)", None),
        ]:
            with self.subTest(outer=outer, inner=inner):
                self.assertEqual(ring_group(outer, inner), want)

    def test_coordinates_and_matching(self):
        self.assertAlmostEqual(degrees("07 24 20.75", 15), 111.0864583, 6)
        self.assertAlmostEqual(degrees("-00 30 00", 1), -0.5)
        points = np.array([[10, 60], [10 + 3 / 3600, 60], [10, 60 + 3 / 3600]])
        self.assertEqual(near(10, 60, points, 2).tolist(), [0, 1])

    def test_scores_and_view(self):
        self.assertEqual(auc(np.array([2, 3]), np.array([0, 1])), 1)
        self.assertEqual(auc(np.array([1, 1]), np.array([1, 1])), 0.5)
        low, high = wilson(5, 10)["ci95"]
        self.assertAlmostEqual(low, 0.2366, 3)
        self.assertAlmostEqual(high, 0.7634, 3)
        self.assertEqual(view(Image.new("RGB", (424, 424)), "half").size, (212, 212))

    def test_holdout_decision_at_the_limits(self):
        def passed(rings, false):
            circuit = {"ring": {"k": rings, "n": 574}, "non-ring": {"k": false, "n": 1760}}
            return decide({"half": {"circuit": circuit}})["passed"]

        self.assertTrue(passed(287, 88))
        self.assertFalse(passed(286, 0))
        self.assertFalse(passed(574, 89))

    def test_holdout_needs_an_intact_lock_and_opens_once(self):
        with tempfile.TemporaryDirectory() as folder:
            root, rule = Path(folder), Path("examples/galaxy/ring-shoulder.json")
            (root / "holdout.lock").write_text("")
            with self.assertRaisesRegex(ValueError, "Not locked"):
                evaluate(root, rule)
            (root / "manifest.csv").write_text("changed")
            names = ["experiments/ring_eval.py", "experiments/circuit_compiler.py", "experiments/galaxy_circuit.py",
                     "docs/RING-EVALUATION.md", str(rule), str(root / "manifest.csv")]
            (root / "holdout.lock").write_text("".join(f"{'0' * 64}  {n}\n" for n in names))
            with self.assertRaisesRegex(ValueError, "Changed since locking"):
                evaluate(root, rule)
            (root / "holdout-ring-shoulder.csv").write_text("")
            with self.assertRaisesRegex(FileExistsError, "already opened"):
                evaluate(root, rule)
