import unittest

import torch
from torch.nn import functional as F

from experiments.prototypes import class_head, merge, prompt_list
from experiments.vision import CLASSES, PROMPTS


class PrototypeTest(unittest.TestCase):
    def test_means_reproduce_nearest_class_and_whitening_is_translation_invariant(self):
        x = torch.tensor([[1., 1.], [3., 1.], [7., 1.], [9., 3.]])
        y = torch.tensor([0, 0, 1, 1])
        query = torch.tensor([[2., 2.], [4., 1.], [9., 4.]])
        expected = torch.cdist(query, torch.tensor([[2., 1.], [8., 2.]])).argmin(1)
        for whiten in (False, True):
            head = class_head(x, y, 2, whiten)
            values = F.linear(query, **head)
            shifted = class_head(x + 10, y, 2, whiten)
            torch.testing.assert_close(F.linear(query + 10, **shifted), values)
            if not whiten:
                torch.testing.assert_close(values.argmax(1), expected)
        with self.assertRaises(ValueError):
            class_head(x, y, 3, False)

    def test_merge_changes_only_specified_columns_and_bias(self):
        head = {"weight": torch.randn(3, 5), "bias": torch.randn(3)}
        before = {k: v.clone() for k, v in head.items()}
        correction = {"columns": torch.tensor([3, 1]), "weight": torch.randn(3, 2),
                      "bias": torch.randn(3)}
        x = torch.randn(5, 5)
        expected = F.linear(x, **head) + F.linear(x[:, [3, 1]], correction["weight"], correction["bias"])
        torch.testing.assert_close(F.linear(x, **merge(head, correction)), expected)
        torch.testing.assert_close(merge(head, None), before)
        torch.testing.assert_close(head, before)

    def test_prompts_are_fixed_and_aligned(self):
        texts = prompt_list()
        self.assertEqual(len(texts), 7 * len(CLASSES))
        self.assertEqual(texts[:10], PROMPTS)
        for i, text in enumerate(texts):
            self.assertTrue(text.endswith(CLASSES[i % 10] + "."))
