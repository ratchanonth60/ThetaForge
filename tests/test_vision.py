from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from benchmarks import cifar10
from experiments import vision
from experiments.compare_myopia import _align
from experiments.compare_vision import paired_gap, reference_predictions, summarize


class VisionTest(TestCase):
    def test_text_head_reproduces_scaled_cosine_ranking_and_logits(self):
        images, text = torch.randn(7, 32), torch.randn(10, 32)
        scale, bias = torch.tensor([2.5]), torch.tensor([-14.0])
        head = vision._siglip_head(text, scale, bias)
        expected = (F.normalize(images) @ F.normalize(text).T) * scale.exp() + bias
        torch.testing.assert_close(head(F.normalize(images)), expected)
        self.assertEqual(vision.PROMPTS[0], "a photo of an airplane.")
        self.assertEqual(vision.PROMPTS[-1], "a photo of a truck.")

    def test_locked_readouts_precede_both_tests_and_use_raw_images(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "run"
            targets = list(range(10)) * 5
            data = np.zeros((50, 32, 32, 3), dtype=np.uint8)
            data[:, 0, 0, 0] = targets
            dataset = SimpleNamespace(data=data, targets=targets, classes=vision.CLASSES)
            val = SimpleNamespace(dataset=dataset, indices=list(reversed(range(50))))
            head = nn.Linear(48, 10)
            with torch.no_grad():
                head.weight.copy_(torch.eye(10, 48))
                head.bias.zero_()

            def encode(images):
                self.assertTrue(torch.is_inference_mode_enabled())
                self.assertEqual(images.dtype, np.uint8)
                return F.one_hot(torch.as_tensor(images[:, 0, 0, 0]).long(), 48).float()

            def locked(_):
                saved = json.loads((out / "selection.json").read_text())
                self.assertNotIn("cifar10", saved)
                self.assertEqual(len(set(saved["channels"])), 32)
                self.assertEqual(saved["channel_candidates"], 256)
                for mode in ("original", "edited"):
                    self.assertTrue((out / f"{mode}.safetensors").exists())
                return dataset

            with patch.object(vision, "_load_reference", return_value=(encode, head, {"checkpoint": "fixture"})), \
                    patch.object(cifar10, "load_datasets", return_value=(None, val, None)) as load, \
                    patch.object(cifar10, "load_test", side_effect=locked), \
                    patch.object(cifar10, "load_cifar101", return_value=(data, targets[::-1])):
                result = vision.run("vit", out, root, batch_size=7)
                load.assert_called_once_with(root, include_test=False)
                with self.assertRaises(FileExistsError):
                    vision.run("vit", out, root)
            labels = load_file(out / "validation.safetensors")["labels"]
            self.assertEqual(labels.tolist(), targets[::-1])
            self.assertEqual(result["cifar10"]["original"]["accuracy"], 1.0)
            self.assertEqual(result["cifar101"]["original"]["accuracy"], 0.0)
            self.assertEqual(result["cifar10"]["broken"], 0)
            torch.testing.assert_close(load_file(out / "original.safetensors"), head.state_dict())
            model, preds = reference_predictions(out, "cifar10", data, np.asarray(targets))
            self.assertEqual(model, "fixture")
            self.assertEqual(preds["original"].tolist(), targets)
            self.assertEqual(preds["after_bias"].tolist(), targets)
            with self.assertRaisesRegex(ValueError, "different cifar10 inputs"):
                reference_predictions(out, "cifar10", data[::-1], np.asarray(targets))
            with self.assertRaisesRegex(ValueError, "different cifar10 inputs"):
                reference_predictions(out, "cifar10", data, np.asarray(targets[::-1]))
            # Scaling preserves top-1 accuracy but invalidates the reported cross-entropy.
            save_file({k: v * 2 for k, v in head.state_dict().items()}, out / "original.safetensors")
            with self.assertRaisesRegex(ValueError, "Could not reproduce"):
                reference_predictions(out, "cifar10", data, np.asarray(targets))

    def test_rejects_unexpected_class_order_before_encoding(self):
        with TemporaryDirectory() as tmp:
            val = SimpleNamespace(dataset=SimpleNamespace(classes=vision.CLASSES[::-1]))
            with patch.object(vision, "_load_reference", return_value=(None, nn.Linear(32, 10), {})), \
                    patch.object(cifar10, "load_datasets", return_value=(None, val, None)), \
                    patch.object(cifar10, "load_test") as test:
                with self.assertRaisesRegex(ValueError, "label order"):
                    vision.run("vit", Path(tmp) / "run", Path(tmp))
                test.assert_not_called()

    def test_corrupt_transfer_set_rejected_before_loading(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "cifar10.1"
            folder.mkdir()
            (folder / "cifar10.1_v6_data.npy").write_bytes(b"unverified")
            with self.assertRaisesRegex(ValueError, "checksum"):
                cifar10.load_cifar101(tmp)


class ComparisonTest(TestCase):
    def test_per_image_bootstrap_keeps_model_seeds_together(self):
        labels = np.arange(10)
        predictions = np.stack([labels, (labels + 1) % 10])
        stats = summarize({"pair": predictions}, labels)["pair"]
        self.assertEqual(stats["accuracy"], 0.5)
        self.assertEqual(set(stats["recall"].values()), {0.5})
        paired = paired_gap(np.ones(10, dtype=bool), (predictions == labels).mean(0))
        self.assertEqual(paired, {"delta_pp": 50., "interval_pp": [50., 50.]})
        with self.assertRaisesRegex(ValueError, "aligned"):
            paired_gap(np.ones(9), np.zeros(10))

    def test_archive_matches_pixels_labels_and_unique_source_ids(self):
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        data = SimpleNamespace(data=[rgb], targets=[3])
        encoded = BytesIO()
        Image.fromarray(rgb).save(encoded, format="PNG")
        sample = ("batch_1_image_0", encoded.getvalue(), 3)
        self.assertEqual(_align([sample], data), [0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            _align([sample, sample], data)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            _align([(sample[0], sample[1], 4)], data)
        rgb[0, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, "mismatch"):
            _align([sample], data)
