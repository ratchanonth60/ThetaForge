import io
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.galaxy_eval import labels, run, score, split_indices


class GalaxyEvalTest(unittest.TestCase):
    def test_holdout_excludes_entire_prior_pool_and_duplicate_blobs(self):
        blobs = [str(i).encode() for i in range(7 * 4100)]
        original = np.repeat(np.arange(7), 4100)
        order = sorted(range(4100), key=lambda i: sha256(blobs[i]).digest())
        blobs[order[-1]] = blobs[order[2010]]
        validation = split_indices(original, blobs, False)
        holdout = split_indices(original, blobs, True)
        self.assertTrue(validation)
        self.assertFalse(set(validation) & set(holdout))
        self.assertFalse(set(order[:2000]) & set(holdout))
        self.assertEqual(len({blobs[i] for i in holdout}), len(holdout))
        self.assertEqual(np.bincount(original[holdout]).tolist(), [2000] * 7)

    def test_only_matching_validation_can_open_the_holdout_and_only_once(self):
        def samples(holdout):
            blob = io.BytesIO()
            Image.new("RGB", (8, 8), "white" if holdout else "black").save(blob, format="PNG")
            return [(int(holdout), blob.getvalue(), 0, 0)]

        with tempfile.TemporaryDirectory() as tmp, patch("experiments.galaxy_eval.samples", side_effect=samples) as read:
            root = Path(tmp) / "new"
            with self.assertRaises(FileNotFoundError):
                run(root, True)
            read.assert_not_called()
            self.assertEqual(run(root)["base_accuracy"], 1.)
            lock = root / "selection.json"
            saved = lock.read_bytes()
            stale = json.loads(saved)
            stale["config"]["weight_sha256"]["base"] = "changed"
            lock.write_text(json.dumps(stale))
            with self.assertRaisesRegex(ValueError, "changed"):
                run(root, True)
            lock.write_bytes(saved)
            csv = root / "validation.csv"
            original = csv.read_bytes()
            csv.write_bytes(original + b"changed")
            with self.assertRaisesRegex(ValueError, "changed"):
                run(root, True)
            csv.write_bytes(original)
            self.assertEqual(read.call_count, 1)
            self.assertEqual(run(root, True)["base_accuracy"], 1.)
            with self.assertRaises(FileExistsError):
                run(root, True)
            self.assertEqual(read.call_count, 2)

    def test_conditional_votes_and_ambiguous_targets(self):
        votes = {}

        def put(question, total, **answers):
            for answer, counts in {"total-votes": total, **answers}.items():
                votes[f"{question}-euclid_{answer}"] = np.array(counts)

        z = [0] * 6
        put("smooth-or-featured", [5] * 6, problem=[5, 5, 0, 0, 0, 0], smooth=z,
            **{"featured-or-disk": [0, 0, 5, 5, 5, 5]})
        put("merging", [5] * 6, merger=[0, 0, 0, 0, 0, 2], **{"major-disturbance": [0, 0, 0, 0, 0, 1]})
        put("how-rounded", z, round=z, **{"in-between": z, "cigar-shaped": z})
        put("disk-edge-on", [0, 0, 5, 5, 5, 5], yes=z, no=[0, 0, 5, 5, 5, 5])
        put("has-spiral-arms", [0, 0, 5, 5, 5, 5], yes=[0, 0, 4, 5, 5, 5])
        put("problem", [5, 2, 0, 0, 0, 0], star=[3, 2, 0, 0, 0, 0], artifact=[2, 0, 0, 0, 0, 0], zoom=z)
        put("bar", [0, 0, 5, 5, 4, 0], strong=[0, 0, 2, 0, 1, 0],
            weak=[0, 0, 1, 0, 1, 0], no=[0, 0, 2, 5, 2, 0])
        original, extended = labels(votes)
        self.assertEqual(original.tolist(), [0, 0, 6, 6, 6, -1])
        self.assertEqual(extended.tolist(), [8, -1, 7, 6, -1, -1])

    def test_same_rows_for_the_comparison_and_no_credit_for_unknown_votes(self):
        report = score(np.array([6, 6, 6, 0, 2]), np.array([7, 6, -1, 8, 2]),
                       np.array([6, 6, 6, 0, 0]), np.array([7, 7, 7, 8, 8]))
        self.assertEqual(report["base_accuracy"], 4 / 5)
        fine = report["extended"]
        self.assertEqual((fine["n"], fine["fixes"], fine["regressions"]), (4, 2, 1))
        self.assertEqual((fine["before"], fine["after"]), (1 / 4, 2 / 4))
        self.assertEqual(fine["additions"]["barred-spiral"]["precision"], 1 / 2)
        self.assertEqual(fine["additions"]["star"]["recall"], 1.)
