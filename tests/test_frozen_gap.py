import unittest

import numpy as np
import torch
from torch.nn import functional as F

from experiments.frozen_gap import (accuracy, add_lora, fit_probe, frozen_scores, in_validation,
                                    lora_state, preprocess, subset)


class FrozenGapTest(unittest.TestCase):
    def test_zero_initialized_lora_matches_frozen_encoder_and_trains_only_adapters(self):
        from transformers import SiglipVisionConfig, SiglipVisionModel

        torch.manual_seed(0)
        config = SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                    num_attention_heads=2, image_size=32, patch_size=16)
        encoder = SiglipVisionModel(config).eval().requires_grad_(False)
        pixels = torch.randn(3, 3, 32, 32)
        before = encoder(pixel_values=pixels).pooler_output
        parameters = add_lora(encoder, seed=7)
        torch.testing.assert_close(encoder(pixel_values=pixels).pooler_output, before)
        self.assertEqual(len(parameters), 2 * 2 * config.num_hidden_layers)
        self.assertEqual({n for n, p in encoder.named_parameters() if p.requires_grad}, set(lora_state(encoder)))
        encoder(pixel_values=pixels).pooler_output.sum().backward()
        self.assertTrue(all(p.grad is not None for p in parameters))

    def test_probe_folds_standardization_and_frozen_arms_separate_clusters(self):
        generator = torch.Generator().manual_seed(0)
        centers = torch.randn(3, 8, generator=generator) * 4
        labels = torch.arange(3).repeat_interleave(20)
        x = centers[labels] + torch.randn(60, 8, generator=generator) * 3 + 50
        query_labels = torch.arange(3).repeat_interleave(10)
        query = centers[query_labels] + torch.randn(30, 8, generator=generator) * 3 + 50
        head = fit_probe(x, labels, 1e-3)
        z_mean, z_std = x.double().mean(0), x.double().std(0, unbiased=False)
        raw = F.linear(query.double(), **head)
        standardized = F.linear((query.double() - z_mean) / z_std, head["weight"] * z_std,
                                head["bias"] + head["weight"] @ z_mean)
        torch.testing.assert_close(raw, standardized)
        for arm, setting in (("prototype", None), ("lda", None), ("gaussian", 1.), ("probe", 1e-3)):
            self.assertGreater(accuracy(frozen_scores(arm, setting, x, labels, query), query_labels), 0.8, arm)

    def test_splits_and_support_sets_are_deterministic(self):
        images = np.random.default_rng(0).integers(0, 256, (400, 4, 4, 3), dtype=np.uint8)
        assignment = [in_validation(image) for image in images]
        self.assertEqual(assignment, [in_validation(image.copy()) for image in images])
        self.assertTrue(0.05 < np.mean(assignment) < 0.3)
        labels = torch.arange(4).repeat(10)
        first, again = subset(labels, 3, seed=2), subset(labels, 3, seed=2)
        torch.testing.assert_close(first, again)
        self.assertEqual(torch.bincount(labels[first]).tolist(), [3] * 4)
        self.assertEqual(len(subset(labels, None, 0)), 40)
        with self.assertRaises(ValueError):
            subset(labels, 11, 0)

    def test_preprocess_matches_siglip_normalization(self):
        images = torch.full((1, 224, 224, 3), 255, dtype=torch.uint8)
        torch.testing.assert_close(preprocess(images, torch.device("cpu")), torch.ones(1, 3, 224, 224))


if __name__ == "__main__":
    unittest.main()
