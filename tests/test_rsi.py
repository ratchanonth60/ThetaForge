"""Run with python tests/test_rsi.py OUTPUT_DIR and the repository on PYTHONPATH."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from agents.rsi import decide
from core.decoder import ThetaDecoder
from evolution.population import SearchSettings
from experiments.rsi import run_loop
from experiments.run import run_experiment
from test_experiment import RoundTripFixture


def fixture_trial(directory, seed, scale, revision):
    images = torch.randn(16, 3, 32, 32, generator=torch.Generator().manual_seed(42))
    labels = torch.arange(16) % 10
    datasets = (TensorDataset(images[:12], labels[:12]), TensorDataset(images[12:], labels[12:]), None)
    search = SearchSettings(generations=1, children=2, hybrid_steps=2, mutation_scale=scale)
    with patch.object(ThetaDecoder, "differentiable", ThetaDecoder.decode):
        report, _ = run_experiment(RoundTripFixture(), datasets, "cpu", seed, 1, 1, 4, search, pilot=True)
    report["config"] = dict(seed=seed, pilot=True, search=asdict(search), benchmark="synthetic",
                            checkpoint="RoundTripFixture", revision=revision, torch=torch.__version__)
    directory.mkdir()
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


class RSITest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "run"

    def test_offline_handoff(self):
        log = run_loop(self.root, "fixture", fixture_trial)
        self.assertEqual(log["status"], "complete")
        self.assertEqual(len(log["trials"]), 13)
        first, second = log["rounds"]
        expected = (0.0125, 0.025) if first["decision"] == "accept" else (0.10, 0.05)
        for row, scale in zip(log["trials"][7:], expected * 3):
            report = json.loads((self.root / row["report"]).read_text())
            self.assertEqual(report["config"]["search"]["mutation_scale"], scale)
            self.assertNotIn("test", report["dataset_sizes"])
        self.assertEqual(second["baseline"], expected[1])
        with self.assertRaises(FileExistsError):
            run_loop(self.root, "fixture", fixture_trial)

    def test_threshold_and_majority(self):
        for values, expected in [([-0.02, -0.01, 0], "accept"), ([-0.1, 0, 0], "reject"),
                                 ([-0.001] * 3, "reject"), ([0] * 3, "reject")]:
            self.assertEqual(decide([dict(delta=d) for d in values])["decision"], expected)

    def test_stop_keeps_accepted_scale(self):
        def trial(directory, seed, scale, revision):
            report = fixture_trial(directory, seed, scale, revision)
            report["latent"]["validation"]["loss"] = scale
            if seed == 2104 and scale == 0.025:
                report["parents"][1]["reconstructed_sha256"] = "0" * 64
            return report

        with self.assertRaisesRegex(ValueError, "Starting networks"):
            run_loop(self.root, "fixture", trial)
        log = json.loads((self.root / "summary.json").read_text())
        self.assertEqual(log["selected_scale"], 0.025)
        self.assertEqual(log["rounds"][1]["decision"], "stop")
        self.assertEqual(log["trials"][7]["scale"], 0.0125)

    def test_invalid_pilot_stops_before_search_rounds(self):
        def trial(directory, seed, scale, revision):
            report = fixture_trial(directory, seed, scale, revision)
            report["adamw"]["candidate_evaluations_in_budget"] = 0
            return report

        with self.assertRaisesRegex(ValueError, "adamw"):
            run_loop(self.root, "fixture", trial)
        log = json.loads((self.root / "summary.json").read_text())
        self.assertEqual(log["rounds"], [])
        self.assertEqual(log["status"], "stop")


if __name__ == "__main__":
    print(run_loop(Path(sys.argv[1]), "fixture", fixture_trial)["rounds"])
