import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.data import TensorDataset

from benchmarks.cifar10 import build_model
from evolution.surgery import edit_readout, edit_threshold
from experiments.surgery import run


class ReadoutTest(TestCase):
    def setUp(self):
        self.head = nn.Linear(2, 2)
        with torch.no_grad():
            self.head.weight.copy_(torch.eye(2))
            self.head.bias.zero_()
        self.features = torch.eye(2).repeat(5, 1)
        self.labels = torch.arange(10) % 2

    def test_scales_only_one_channel_and_leaves_source_alone(self):
        result, steps = edit_readout(self.head, self.features, self.labels)
        self.assertFalse(steps["bias"]["accepted"])
        self.assertTrue(steps["channel"]["accepted"])
        j = steps["channel"]["index"]
        self.assertEqual(steps["channel"]["gain"], 1.5)
        expected = torch.eye(2)
        expected[j, j] = 1.5
        torch.testing.assert_close(result.weight, expected)
        torch.testing.assert_close(self.head.weight, torch.eye(2))
        self.assertIsNone(self.head.weight.grad)

    def test_proposed_offset_depends_on_selection_features_only(self):
        self.features[:6, 0] *= 2
        _, original = edit_readout(self.head, self.features, self.labels)
        self.features[6:] *= 10
        _, alternate = edit_readout(self.head, self.features, self.labels)
        self.assertEqual(original["bias"]["offset"], alternate["bias"]["offset"])

    def test_check_split_can_veto_best_selection_gain(self):
        self.labels[6:] = 1 - self.labels[6:]
        result, steps = edit_readout(self.head, self.features, self.labels)
        self.assertFalse(steps["channel"]["accepted"])
        torch.testing.assert_close(result.weight, self.head.weight)

    def test_uniform_prior_correction(self):
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.copy_(torch.tensor([2., -1.]))
        result, steps = edit_readout(self.head, self.features, self.labels)
        self.assertTrue(steps["bias"]["accepted"])
        self.assertFalse(steps["channel"]["accepted"])
        torch.testing.assert_close(result.bias.softmax(0), torch.tensor([.5, .5]))
        torch.testing.assert_close(self.head.bias, torch.tensor([2., -1.]))

    def test_readout_search_can_use_a_fixed_subset_of_channels(self):
        result, steps = edit_readout(self.head, self.features, self.labels, channels=[1])
        self.assertTrue(steps["channel"]["accepted"])
        self.assertEqual(steps["channel"]["index"], 1)
        torch.testing.assert_close(result.weight[:, 0], self.head.weight[:, 0])
        for invalid in ([], [0, 0], [-1], [2], [0.5]):
            with self.subTest(channels=invalid), self.assertRaises(ValueError):
                edit_readout(self.head, self.features, self.labels, channels=invalid)

    def test_nonfinite_features_are_rejected(self):
        self.features[1, 0] = float("nan")
        with self.assertRaises(ValueError):
            edit_readout(self.head, self.features, self.labels)


class SurgeryTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source.safetensors"
        self.out = self.root / "surgery"
        model = build_model()
        with torch.no_grad():
            for t in model.parameters():
                t.zero_()
            model.fc[-1].bias[0] = 3
        save_file(model.state_dict(), self.source)
        self.validation = TensorDataset(torch.zeros(50, 3, 32, 32), torch.arange(50) % 10)

    def test_batch_locks_all_edits_before_test_and_keeps_sources(self):
        original = self.source.read_bytes()
        second = self.root / "sibling.safetensors"
        second.write_bytes(original)

        def test_only_after_exports(_):
            self.assertEqual(len(list(self.out.glob("*.safetensors"))), 2)
            return TensorDataset(torch.zeros(10, 3, 32, 32), torch.zeros(10, dtype=torch.long))

        with patch("experiments.surgery.cifar10.load_datasets", return_value=(None, self.validation, None)) as load_splits, \
                patch("experiments.surgery.cifar10.load_test", side_effect=test_only_after_exports), \
                patch("torch.Tensor.backward", side_effect=AssertionError("backward called")), \
                patch("torch.optim.AdamW.step", side_effect=AssertionError("optimizer called")):
            run([self.source, second], self.out, self.root)
        load_splits.assert_called_once_with(self.root, include_test=False)
        self.assertEqual(self.source.read_bytes(), original)
        report = json.loads((self.out / "report.json").read_text())
        self.assertEqual(report["test_size"], 10)
        for row in report["models"]:
            self.assertEqual(row["changed_parameters"], {"fc.8.bias": 10})
            # A test regression must not trigger reselection.
            self.assertGreater(row["test"]["edited"]["loss"], row["test"]["original"]["loss"])
            state = load_file(self.out / row["checkpoint"])
            self.assertTrue(torch.allclose(state["fc.8.bias"], state["fc.8.bias"][0].expand(10)))
            for key, weight in load_file(self.source).items():
                if key != "fc.8.bias":
                    self.assertTrue(torch.equal(state[key], weight))
        with self.assertRaises(FileExistsError):
            run([self.source], self.out, self.root)

    def test_altered_export_is_rejected_before_scoring(self):
        def change_export(_):
            save_file(build_model().state_dict(), next(self.out.glob("*.safetensors")))
            return self.validation

        with patch("experiments.surgery.cifar10.load_datasets", return_value=(None, self.validation, None)), \
                patch("experiments.surgery.cifar10.load_test", side_effect=change_export):
            with self.assertRaisesRegex(ValueError, "Edited checkpoint changed"):
                run([self.source], self.out, self.root)

    def test_threshold_mode_exports_only_one_changed_scalar(self):
        model = build_model()
        with torch.no_grad():
            for weight in model.parameters():
                weight.zero_()
            for layer in (0, 2, 4):
                model.fc[layer].weight[0, 0, 1, 1] = 1
            model.fc[4].bias[0] = -1
            model.fc[-1].bias.fill_(-10)
            model.fc[-1].bias[:2] = torch.tensor([-.4, .4])
            model.fc[-1].weight[:2, 0] = torch.tensor([1., -1.])
        source = self.root / "threshold.safetensors"
        save_file(model.state_dict(), source)
        images = torch.zeros(10, 3, 32, 32)
        images[::2, 0] = 1.25
        data = TensorDataset(images, torch.arange(10) % 2)
        with patch("experiments.surgery.cifar10.load_datasets", return_value=(None, data, None)), \
                patch("experiments.surgery.cifar10.load_test", return_value=data):
            record = run([source], self.out, self.root, single_neuron=True)["models"][0]
        self.assertEqual(record["changed_parameters"], {"fc.4.bias": 1})
        self.assertEqual(record["test"]["original"]["accuracy"], .5)
        self.assertEqual(record["test"]["edited"]["accuracy"], 1.)
        state = load_file(self.out / record["checkpoint"])
        self.assertEqual(state["fc.4.bias"][0].item(), -.6875)
        state["fc.4.bias"][0] = -1.
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(state[key], value))

    def test_pilot_does_not_load_test_and_stops_on_bad_input(self):
        with patch("experiments.surgery.cifar10.load_datasets", return_value=(None, self.validation, None)), \
                patch("experiments.surgery.cifar10.load_test", side_effect=AssertionError("test opened")):
            report = run([self.source], self.out, self.root, pilot=True)
            self.assertNotIn("test", report["models"][0])
            bad = load_file(self.source)
            bad["fc.0.weight"][0, 0, 0, 0] = torch.inf
            path = self.root / "bad.safetensors"
            save_file(bad, path)
            with self.assertRaisesRegex(ValueError, "finite"):
                run([path], self.root / "invalid", self.root)


class ThresholdTest(TestCase):
    def test_one_shared_relu_threshold_and_untouched_head(self):
        conv = nn.Conv2d(1, 1, 1)
        head = nn.Linear(1, 2)
        with torch.no_grad():
            conv.weight.fill_(1)
            conv.bias.zero_()
            head.weight.copy_(torch.tensor([[1.], [-1.]]))
            head.bias.copy_(torch.tensor([-.4, .4]))
        x = torch.tensor([.25, -1.]).repeat(5).view(10, 1, 1, 1)
        y = torch.arange(10) % 2
        changed, steps = edit_threshold(conv, head, conv(x), y)
        self.assertTrue(steps["channel"]["accepted"])
        self.assertEqual(steps["channel"]["index"], 0)
        self.assertEqual(conv.bias.item(), 0)
        torch.testing.assert_close(changed.weight, conv.weight)
        self.assertEqual(changed.bias.item(), .3125)
        actual = head(changed(x).relu().flatten(1))
        self.assertTrue(torch.equal(actual.argmax(1), y))
        self.assertAlmostEqual(torch.nn.functional.cross_entropy(actual, y).item(),
                               steps["selected"]["loss"], places=6)
