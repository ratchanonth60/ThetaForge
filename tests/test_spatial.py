import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch
from torch.utils.data import TensorDataset

from benchmarks import cifar10
from evolution.spatial import apply_edit, fit_edit, preserve_confident, rank_columns, spatial_inputs
from experiments.spatial import load_model_edit, predict, select_edit, select_models, summarize_edits
from experiments.vision import CLASSES


class SpatialTest(unittest.TestCase):
    def test_confidence_gate_keeps_source_exactly_even_if_edit_disagrees(self):
        original = torch.tensor([[10., 0.], [1., 0.]])
        edited = original.flip(1)
        actual = preserve_confident(original, edited)
        self.assertTrue(torch.equal(actual[0], original[0]))
        self.assertTrue(torch.equal(actual[1], edited[1]))

    def test_map_preserves_source_logits_and_recovers_location(self):
        model = cifar10.build_model().eval()
        x = torch.randn(6, 3, 32, 32)
        maps = model.fc[:6](x)
        logits, columns, center = spatial_inputs(maps, model.fc[8])
        torch.testing.assert_close(logits, model(x), rtol=0, atol=0)
        self.assertEqual(columns.shape, (6, 800))
        expected = model.fc[8](maps[:, :, 3:12, 3:12].mean((2, 3)))
        torch.testing.assert_close(logits + center, expected)
        example = torch.zeros(2, 32, 15, 15)
        example[0, 0, :3] = 1
        example[1, 0, -3:] = 1
        same, different, _ = spatial_inputs(example, model.fc[8])
        torch.testing.assert_close(same[0], same[1])
        self.assertFalse(torch.allclose(different[0, 32:], different[1, 32:]))
        self.assertFalse(different[:, 32 + 24:].any())

    def test_ranking_prefers_complementary_signals_over_copies(self):
        x = torch.tensor([[1., 1., 1., 0.], [1., 1., -1., 0.],
                          [-1., -1., 1., 0.], [-1., -1., -1., 0.]])
        z = torch.zeros(4, 2)
        y = torch.tensor([1, 1, 1, 0])
        indices = rank_columns(x, z, y, 2)
        self.assertEqual(indices.tolist(), [0, 2])
        with self.assertRaises(ValueError):
            rank_columns(x, z, y, 5)

    def test_fit_folds_standardization_and_leaves_frozen_inputs_alone(self):
        x = torch.tensor([[4., 8.], [4., 12.], [4., 8.], [4., 12.]])
        y = torch.tensor([0, 1, 0, 1])
        z = torch.zeros(4, 2, requires_grad=True)
        edit = fit_edit(x, z, y, torch.tensor([1]), 0.01)
        corrected = apply_edit(z, x, edit)
        self.assertTrue(torch.equal(corrected.argmax(1), y))
        torch.testing.assert_close(corrected[0], -corrected[1], atol=1e-4, rtol=1e-4)
        self.assertIsNone(z.grad)
        self.assertFalse(z.any())
        self.assertFalse(any(t.requires_grad for t in edit.values()))
        with self.assertRaises(ValueError):
            fit_edit(x, z, y, torch.tensor([1, 1]), 0.01)
        with self.assertRaises(ValueError):
            fit_edit(x, z, y, torch.tensor([-1]), 0.01)

    def test_winner_can_be_vetoed_without_trying_runner_up(self):
        z = torch.zeros(10, 2)
        x = torch.ones(10, 1)
        y = torch.tensor([1] * 6 + [0] * 4)
        a = {"gain": torch.tensor(1.)}
        b = {"gain": torch.tensor(0.5)}
        delta = torch.tensor([[0., 2.]]).expand_as(z)
        patch, log = select_edit([(1., a), (0.5, b)], x, z, y, delta)
        self.assertIsNone(patch)
        self.assertEqual(log["setting"], 1.)
        self.assertFalse(log["accepted"])
        torch.testing.assert_close(apply_edit(z, x, patch), z)
        patch, log = select_edit([(1., a), (0.5, b)], x, z, torch.ones_like(y), delta)
        self.assertTrue(log["accepted"])
        torch.testing.assert_close(apply_edit(z, x, patch, delta), delta)

    def test_corrupt_cifar102_rejected_before_numpy_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "cifar10.2"
            folder.mkdir()
            (folder / "cifar102_test.npz").write_bytes(b"not the official archive")
            with self.assertRaisesRegex(ValueError, "checksum"):
                cifar10.load_cifar102(tmp)

    def test_selection_does_not_open_test_and_exports_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint, output = root / "example.safetensors", root / "locked"
            model = cifar10.build_model().eval()
            save_file(model.state_dict(), checkpoint)
            (root / "report.json").write_text(json.dumps({"config": {"seed": 91, "checkpoint": "fixture"}}))
            images = torch.rand(20, 3, 32, 32)
            data = TensorDataset(images, torch.arange(20) % 10)
            data.dataset = type("Labels", (), {"classes": CLASSES})
            with patch.object(cifar10, "load_datasets", return_value=(data, data, None)) as loader, \
                    patch.object(cifar10, "load_test") as test, \
                    patch.object(cifar10, "load_cifar102") as transfer:
                selection = select_models([checkpoint], output, root)
                loader.assert_called_once_with(root, include_test=False)
                test.assert_not_called()
                transfer.assert_not_called()
            row = selection["models"][0]
            self.assertEqual(row["edits"]["global_32"]["proposed_values"], 330)
            self.assertEqual(row["edits"]["spatial_32"]["proposed_values"], 330)
            self.assertTrue((output / "selection.json").exists())
            for name, info in row["edits"].items():
                source, edit = load_model_edit(output, row, name)
                y = predict(source, edit, images)
                self.assertTrue(torch.isfinite(y).all())
                if not info["accepted"]:
                    torch.testing.assert_close(y, model(images))
            with self.assertRaises(FileExistsError):
                select_models([checkpoint], output, root)
            save_file(cifar10.build_model().state_dict(), checkpoint)
            with self.assertRaisesRegex(ValueError, "changed"):
                load_model_edit(output, row, "spatial_32")

    def test_paired_counts_preserve_model_identity(self):
        labels = torch.tensor([1, 2])
        good = torch.eye(10)[labels]
        bad = good.flip(0)
        with tempfile.TemporaryDirectory() as tmp:
            result = summarize_edits({"original": [good, bad], "change": [bad, good]},
                                     labels, Path(tmp) / "out.safetensors")
        paired = result["scores"]["change"]["vs_original"]
        self.assertEqual(paired["fixed"], 2)
        self.assertEqual(paired["broken"], 2)
        self.assertEqual(paired["per_model_delta_pp"], [-100., 100.])
        self.assertEqual(paired["interval_pp"], [0., 0.])
