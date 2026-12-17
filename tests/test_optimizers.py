from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn

from agents.evaluator import Scores
from evolution.population import SearchBudget, SearchSettings, evolve
from evolution.selection import Candidate
from optimizers.hybrid_optimizer import adamw_search
from optimizers.latent_adam import latent_refiner


def loss_as_score(weights):
    loss = -weights["weight"][0, 0].item()
    return Scores(loss, 0.5)


class OptimizerTest(TestCase):
    def setUp(self):
        self.model = nn.Linear(1, 2, bias=False)
        self.parents = []
        for value in (0.0, -1.0):
            weights = {"weight": torch.tensor([[value], [0.0]])}
            self.parents.append(Candidate((weights["weight"],), weights, loss_as_score(weights)))
        self.batch = (torch.ones(2, 1), torch.zeros(2, dtype=torch.long))

    def test_latent_gradient_produces_a_selectable_child_with_matching_weights(self):
        def decode(genome):
            return {"weight": genome[0] * 2}

        settings = SearchSettings(
            generations=1, children=1, alpha=1, mutation_rate=0, hybrid_steps=1, latent_lr=0.1
        )
        polish = latent_refiner(self.model, decode, iter([self.batch]), settings)
        winner, report = evolve(self.parents, decode, loss_as_score, settings, seed=3, refine=polish)

        self.assertLess(winner.validation.loss, self.parents[0].validation.loss)
        torch.testing.assert_close(winner.weights["weight"], decode(winner.genome)["weight"])
        torch.testing.assert_close(self.parents[0].genome[0], torch.zeros(2, 1))
        self.assertEqual(report["optimizer_steps"], 1)

    def test_adamw_uses_the_same_start_and_validation_budget(self):
        settings = SearchSettings(generations=1, children=2, hybrid_steps=1, weights_lr=0.1)
        winner, report = adamw_search(
            self.parents, self.model, iter([self.batch, self.batch]), loss_as_score, settings
        )
        self.assertEqual(report["history"][0]["validation_loss"], self.parents[0].validation.loss)
        self.assertLess(winner.validation.loss, self.parents[0].validation.loss)
        self.assertEqual(report["candidate_evaluations_in_budget"], 2)
        self.assertEqual(report["optimizer_steps"], 2)

    def test_pilot_rejects_zero_gradients_even_when_adamw_would_apply_weight_decay(self):
        settings = SearchSettings(hybrid_steps=1)
        polish = latent_refiner(
            self.model, lambda genome: {"weight": genome[0] * 0},
            iter([self.batch]), settings, check_gradients=True,
        )
        with self.assertRaisesRegex(ValueError, "only zero latent gradients"):
            polish(self.parents[1].genome, SearchBudget(None))

    def test_adamw_keeps_parent_when_the_first_evaluation_exceeds_budget(self):
        elapsed = 0.0

        def batches():
            nonlocal elapsed
            elapsed = 2.0
            yield self.batch

        with patch("evolution.population.perf_counter", side_effect=lambda: elapsed):
            winner, report = adamw_search(
                self.parents, self.model, batches(), loss_as_score,
                SearchSettings(seconds=1, hybrid_steps=1, weights_lr=0.1),
            )
        self.assertIs(winner, self.parents[0])
        self.assertEqual(report["candidate_proposals_started"], 1)
        self.assertEqual(report["candidate_evaluations_started"], 0)
        self.assertEqual(report["candidate_evaluations_in_budget"], 0)
