import random
import unittest

import numpy as np

from experiments.hand_model import BOS, VOCAB, adds, build
from experiments.hand_transformer import Layer, Transformer


class EngineTest(unittest.TestCase):
    def test_zero_weights_guess_uniformly(self):
        zero = Transformer(np.zeros((9, 4)), np.zeros((8, 4)), [Layer()], np.zeros((4, 9)))
        np.testing.assert_allclose(zero.log_probs([1, 2, 3]), -np.log(9))

    def test_future_tokens_change_nothing(self):
        r = np.random.default_rng(0)
        layer = Layer([tuple(r.normal(size=s) for s in ((6, 3), (6, 3), (6, 5), (5, 6)))],
                      (r.normal(size=(6, 7)), r.normal(size=7), r.normal(size=(7, 6))))
        model = Transformer(r.normal(size=(9, 6)), r.normal(size=(8, 6)), [layer], r.normal(size=(6, 9)))
        a, b = model.logits([1, 2, 3, 4, 5]), model.logits([1, 2, 3, 8, 0])
        np.testing.assert_allclose(a[:3], b[:3])
        self.assertFalse(np.allclose(a[3:], b[3:]))


class HandModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build()

    def test_size_and_causality(self):
        self.assertLessEqual(self.model.parameters()[0], 100_000_000)
        a, b = (self.model.logits([BOS, *t]) for t in (b"the cat sat", b"the cat 1+1"))
        np.testing.assert_allclose(a[:9], b[:9], atol=1e-9)

    def test_addition(self):
        r = random.Random(0)
        cases = [(0, 0), (9, 1), (5, 0), (1, 999), (999, 1), (10**30 - 1, 1), (12345, 67), (67, 12345), (100, 900)]
        cases += [(r.randrange(10 ** r.randint(1, 40)), r.randrange(10 ** r.randint(1, 40))) for _ in range(20)]
        for x, y in cases:
            with self.subTest(x=x, y=y):
                self.assertTrue(adds(self.model, x, y))

    def test_addition_by_real_decoding_and_inside_text(self):
        for prompt, answer in ((b"58+67=", b"125\n"), (b"In 1999 it had 7 dogs. 95+5=", b"100\n"),
                               (b"3+4=7\n88+13=", b"101\n")):
            start = [BOS, *prompt]
            out = self.model.generate(start, 10, 20)[len(start):]
            self.assertEqual(bytes(c for c in out if c < 256), answer)

    def test_copies_text_it_has_seen(self):
        # Six matching bytes ("e Zorv") are enough to trust the copy; four would only get even odds.
        p = np.exp(self.model.log_probs([BOS, *b"The Zorvantis is old. Many people visit the Zorv"]))
        np.testing.assert_allclose(p.sum(axis=1), 1)
        self.assertEqual(p.shape[1], VOCAB)
        self.assertGreater(p[-1, ord("a")], 0.7)

    def test_typed_words_complete_only_at_a_word_start(self):
        def chance(text, c):
            return np.exp(self.model.log_probs([BOS, *text])[-1, ord(c)])

        self.assertGreater(chance(b"xx 5 governme", "n"), 0.6)
        self.assertGreater(chance(b"xx 5 Governm", "e"), 0.6)
        self.assertGreater(chance(b"xx 5 wh", "i"), 4 * chance(b"xx 5 zwh", "i"))

    def test_solver_costs_text_nothing_unless_a_sum_appears(self):
        from experiments.hand_model import build
        plain = build(solver=False)
        for text in (b"The [[Roman]] army, in 1999, had == 5 == units; x=3 and y+2.", b"so 1+1=2 and 3+4=7."):
            ids = [BOS, *text]
            gap = np.abs(self.model.log_probs(ids)[:-1] - plain.log_probs(ids)[:-1])[np.arange(len(text)), list(text)[1:] + [0]][:-1]
            if b"=" in text and b"+" in text:
                self.assertLess(gap.sum() / np.log(2), 3 * 32)  # each digit after '=' costs at most ~30 bits
            else:
                self.assertLess(gap.max(), 1e-6)

    def test_equals_sign_in_markup_does_not_start_the_solver(self):
        for text in (b"== History ==", b"x+5=", b"width=30", b"+5=", b"5+="):
            self.assertLess(self.model.logits([BOS, *text])[-1, BOS:].max(), -30)


if __name__ == "__main__":
    unittest.main()
