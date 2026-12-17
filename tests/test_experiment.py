from dataclasses import dataclass
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from agents.evaluator import Scores
from core.decoder import ThetaDecoder
from evolution.population import SearchSettings, breed, evolve
from evolution.selection import Candidate
from experiments.run import _weights_sha256, run_experiment


@dataclass
class EncodedFixture:
    latents: list
    state_dict: dict


class RoundTripFixture:
    def __init__(self):
        self.decode_count = 0

    def encode(self, model, *, batch_size):
        state = model.state_dict()
        return EncodedFixture([tensor * 2 for tensor in state.values()], state)

    def decode(self, item, *, batch_size):
        self.decode_count += 1
        weights = {key: tensor / 4 for key, tensor in zip(item.state_dict, item.latents)}
        return SimpleNamespace(state_dict=weights)


class ExperimentTest(TestCase):
    def test_weight_digest_uses_tensor_contents_and_layout_independent_of_key_order(self):
        value = torch.tensor([1.0, 2.0])
        bias = torch.tensor(0, dtype=torch.bfloat16)
        digest = _weights_sha256({"weight": value, "bias": bias})
        self.assertEqual(digest, _weights_sha256({"bias": bias, "weight": value.clone()}))
        for name, other in (
            ("renamed", value), ("weight", value.view(torch.int32)),
            ("weight", value.reshape(2, 1)), ("weight", value + 1),
        ):
            self.assertNotEqual(digest, _weights_sha256({name: other, "bias": bias}))

    def test_search_uses_shared_parents_and_holds_out_test_examples(self):
        rng = torch.Generator().manual_seed(42)
        images = torch.randn(24, 3, 32, 32, generator=rng)
        labels = torch.arange(24) % 10
        train = TensorDataset(images[:12], labels[:12])
        validation = TensorDataset(images[12:18], labels[12:18])
        test_reads = []

        class TestDataset(TensorDataset):
            def __getitem__(self, index):
                test_reads.append(index)
                return super().__getitem__(index)

        codec = RoundTripFixture()

        def assert_held_out(*args, **kwargs):
            self.assertEqual(test_reads, [])
            return evolve(*args, **kwargs)

        with patch("experiments.run.evolve", side_effect=assert_held_out):
            report, winners = run_experiment(
                codec, (train, validation, TestDataset(images[18:], labels[18:])), "cpu", 5, 1, 1, 8,
                SearchSettings(generations=2, children=3),
            )

        self.assertEqual(codec.decode_count, 8)
        self.assertNotIn("reconstructed_sha256", report["parents"][0])
        self.assertEqual(set(winners), {"reconstructed", "latent", "weights"})
        self.assertAlmostEqual(report["parents"][0]["relative_weight_l2"], 0.5)
        self.assertTrue(test_reads)
        for name in ("latent", "weights"):
            arm = report[name]
            self.assertEqual(arm["candidate_evaluations_in_budget"], 6)
            history = [row["validation_loss"] for row in arm["history"]]
            self.assertEqual(history, sorted(history, reverse=True))
            starting_loss = min(p["reconstructed_validation"]["loss"] for p in report["parents"])
            self.assertEqual(history[0], starting_loss)
            self.assertIn("accuracy", arm["test"])

    def test_crossover_weights_and_zero_mutation(self):
        result = breed(
            (torch.tensor([4.0, 8.0]),), (torch.tensor([0.0, 4.0]),),
            SearchSettings(alpha=0.25, mutation_rate=0), torch.Generator().manual_seed(1),
        )
        torch.testing.assert_close(result[0], torch.tensor([1.0, 5.0]))

    def test_hybrid_runs_all_four_arms_from_the_same_reconstruction(self):
        rng = torch.Generator().manual_seed(6)
        images = torch.randn(12, 3, 32, 32, generator=rng)
        labels = torch.arange(12) % 10
        datasets = tuple(TensorDataset(images[i:i + 4], labels[i:i + 4]) for i in (0, 4, 8))
        settings = SearchSettings(generations=1, children=2, hybrid_steps=1)

        # The fixture's decode is differentiable and uses the same weights in scoring.
        with patch.object(ThetaDecoder, "differentiable", ThetaDecoder.decode):
            report, winners = run_experiment(
                RoundTripFixture(), datasets, "cpu", 7, 1, 1, 4, settings,
            )
        self.assertEqual(set(winners), {"reconstructed", "latent", "weights", "hybrid", "adamw"})
        starting_loss = min(p["reconstructed_validation"]["loss"] for p in report["parents"])
        for arm in ("latent", "weights", "hybrid", "adamw"):
            self.assertEqual(report[arm]["history"][0]["validation_loss"], starting_loss)
            self.assertEqual(report[arm]["candidate_evaluations_in_budget"], 2)
            self.assertEqual(report[arm]["optimizer_steps"], 2 if arm in ("hybrid", "adamw") else 0)
            self.assertIn("accuracy", report[arm]["test"])

    def test_pilot_checks_crossover_and_mutation_without_reading_test(self):
        images = torch.randn(12, 3, 32, 32, generator=torch.Generator().manual_seed(6))
        labels = torch.arange(12) % 10

        class UnreadableTestDataset(TensorDataset):
            def __getitem__(self, index):
                raise AssertionError("Pilot must not read test examples")

            def __len__(self):
                raise AssertionError("Pilot must not inspect the test dataset")

        datasets = (
            TensorDataset(images[:4], labels[:4]),
            TensorDataset(images[4:8], labels[4:8]),
            UnreadableTestDataset(images[8:], labels[8:]),
        )
        args = (datasets, "cpu", 7, 1, 1, 4, SearchSettings(generations=1, children=1))
        with patch.object(ThetaDecoder, "differentiable", ThetaDecoder.decode):
            report, winners = run_experiment(RoundTripFixture(), *args, pilot=True)
        for parent in report["parents"]:
            self.assertRegex(parent["reconstructed_sha256"], r"^[0-9a-f]{64}$")
        best = report["parents"][report["best_reconstructed_parent_index"]]
        self.assertEqual(best["reconstructed_sha256"], _weights_sha256(winners["reconstructed"]))
        diagnostics = report["diagnostics"]
        self.assertEqual(diagnostics["crossover_endpoints"], [
            {"alpha": 1, "parent_index": 0, "relative_weight_l2": 0.0},
            {"alpha": 0, "parent_index": 1, "relative_weight_l2": 0.0},
        ])
        for mutation in diagnostics["mutation"]["samples"]:
            self.assertGreater(mutation["latent_relative_weight_l2"], 0)
            self.assertAlmostEqual(mutation["latent_relative_weight_l2"], mutation["weights_relative_weight_l2"])
        self.assertEqual(len(diagnostics["mutation"]["samples"]), 8)
        self.assertGreater(diagnostics["hybrid_step"]["relative_latent_l2"], 0)
        self.assertNotIn("test", report["latent"])
        self.assertNotIn("original_test", report["parents"][0])
        self.assertGreaterEqual(report["parents"][0]["theta_roundtrip_wall_seconds"], 0)

        class ReferenceDependentDecoder(RoundTripFixture):
            def encode(self, model, *, batch_size):
                item = super().encode(model, batch_size=batch_size)
                # A fixed marker makes the two reference contexts distinct.
                key = "fc.0.weight"
                item.state_dict[key] = torch.full_like(item.state_dict[key], self.decode_count)
                return item

            def decode(self, item, *, batch_size):
                result = super().decode(item, batch_size=batch_size)
                result.state_dict["fc.0.weight"] += item.state_dict["fc.0.weight"]
                return result

        with self.assertRaisesRegex(ValueError, "Crossover alpha=0.*parent 1"):
            run_experiment(ReferenceDependentDecoder(), *args, pilot=True)

    def test_candidate_finishing_after_deadline_cannot_win(self):
        elapsed = 0.0
        weight = torch.tensor([1.0])
        parent = Candidate((weight,), {"weight": weight}, Scores(2.0, 0.5))

        def score(_weights):
            nonlocal elapsed
            elapsed += 2.0
            return Scores(1.0, 0.9)

        with patch("evolution.population.perf_counter", side_effect=lambda: elapsed):
            winner, stats = evolve(
                [parent, parent], lambda genome: {"weight": genome[0]}, score,
                SearchSettings(seconds=1, children=1), seed=1,
            )

        self.assertIs(winner, parent)
        self.assertEqual(stats["candidate_evaluations_started"], 1)
        self.assertEqual(stats["candidate_evaluations_in_budget"], 0)
        self.assertEqual(stats["search_wall_seconds"], 2.0)

    def test_decode_finishing_after_deadline_does_not_start_validation(self):
        elapsed = 0.0
        weight = torch.tensor([1.0])
        parent = Candidate((weight,), {"weight": weight}, Scores(2.0, 0.5))

        def decode(genome):
            nonlocal elapsed
            elapsed += 2.0
            return {"weight": genome[0]}

        def score(_weights):
            self.fail("Validation must not start after the deadline")

        with patch("evolution.population.perf_counter", side_effect=lambda: elapsed):
            winner, stats = evolve(
                [parent, parent], decode, score, SearchSettings(seconds=1, children=1), seed=1,
            )
        self.assertIs(winner, parent)
        self.assertEqual(stats["candidate_proposals_started"], 1)
        self.assertEqual(stats["candidate_evaluations_started"], 0)
        self.assertEqual(stats["candidate_evaluations_in_budget"], 0)
