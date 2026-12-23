import random
import tempfile
import unittest
from itertools import permutations

import numpy as np

from experiments.hand_lookup import lookup, lookup_model
from experiments.hand_model import BOS, VOCAB, adds, build, score_text, spans
from experiments.hand_transformer import Layer, Transformer
from experiments.hand_words import words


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


class LiteralWeightsTest(unittest.TestCase):
    def test_both_keys_of_every_pairing(self):
        model = lookup_model()
        self.assertEqual(model.parameters(), (240, 46))
        for a, b, c, d in permutations("ABCD"):
            self.assertEqual(lookup(model, f"{a}{b} {c}{d} {a}"), b)
            self.assertEqual(lookup(model, f"{a}{b} {c}{d} {c}"), d)

    def test_output_depends_on_the_second_head(self):
        model = lookup_model()
        model.layers[1].heads[0][3].fill(0)
        self.assertEqual(lookup(model, "AC BD A"), "#")
        with self.assertRaises(ValueError):
            lookup(model, "AC BD C")


class ScoringTest(unittest.TestCase):
    def test_practice_chunks_stay_on_the_declared_split(self):
        practice = spans("practice", 48)
        self.assertEqual(len(practice), 48)
        self.assertEqual(practice[::3], spans("practice", 16))
        self.assertTrue(all(0 <= lo < hi <= 90_000_000 and hi - lo == 4095 for lo, hi in practice))

    def test_truncated_chunk_is_not_scored_as_full(self):
        with tempfile.NamedTemporaryFile() as f:
            f.write(b"short")
            f.flush()
            with self.assertRaisesRegex(ValueError, "Truncated"):
                score_text(f.name, "practice", 1, 1)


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
        cases = [(0, 0), (9, 1), (5, 0), (1, 999), (999, 1), (10**30 - 1, 1), (12345, 67), (67, 12345), (100, 900),
                 (10**120 - 1, 1)]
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

    def test_name_follows_the_prompt_across_case_and_punctuation(self):
        for suffix in (b"vantis", b"bendel"):
            prompt = [BOS, *b"[[Zor", *suffix, *b"]] is a town. In zor"]
            self.assertEqual(self.model.generate(prompt, 10, len(suffix))[len(prompt):], list(suffix))

    def test_phrase_completion_needs_a_word_boundary(self):
        for prompt, target in ((b"United ", b"States "), (b"New ", b"York "), (b"The Pacific ", b"Ocean ")):
            ids = [BOS, *prompt]
            out = self.model.generate(ids, 10, len(target))
            self.assertEqual(out[len(ids):], list(target))
        self.assertNotEqual(self.model.logits([BOS, *b"xUnited "])[-1].argmax(), ord("S"))

    def test_markup_delimiters_end_and_templates_help(self):
        for prefix, mark in ((b"[[", "["), (b"]]", "]"), (b"{{", "{"), (b"}}", "}")):
            p = np.exp(self.model.log_probs([BOS, *prefix])[-1])
            self.assertLess(p[ord(mark)], 0.1)
        p = np.exp(self.model.log_probs([BOS, *b"[[en:Test]] [[de:Text]] [[fr"])[-1])
        self.assertGreater(p[ord(":")], 0.1)

    def test_word_at_start_of_chunk_and_spelling_outside_dictionary(self):
        for prefix, letter in ((b"Th", "e"), (b"the", " "), (b"zq", "u")):
            with self.subTest(prefix=prefix):
                p = np.exp(self.model.log_probs([BOS, *prefix])[-1])
                self.assertGreater(p[ord(letter)], 0.5)

    def test_unlisted_stems_use_english_endings(self):
        for prefix, letter in ((b"klimati", "o"), (b"entolog", "y"), (b"abexing", " ")):
            p = np.exp(self.model.log_probs([BOS, *prefix])[-1])
            self.assertGreater(p[ord(letter)], 0.25)

    def test_word_ending_needs_a_stem(self):
        start, ending = (np.exp(self.model.log_probs([BOS, *s])[-1, 32]) for s in (b"ous", b"zabous"))
        self.assertLess(start, 0.25)
        self.assertGreater(ending, 0.5)

    def test_word_endings_keep_typed_entries(self):
        table = words()
        expected = {"churches", "journeys", "territories", "applying", "combined", "studied"}
        self.assertFalse(expected - table.keys())
        self.assertGreater(table["countries"], table["country"] / 4)
        self.assertFalse({"thes", "withs", "citys", "combineed"} & table.keys())

    def test_word_memory_needs_a_start_and_ignores_case(self):
        off = build(word_memory=False)
        for example, matches in ((b"[[Qifroos]]", True), (b"[[Aqifroos]]", False)):
            ids = [BOS, *example, *b" is a town. In QIF"]
            on_p, off_p = (np.exp(model.log_probs(ids)[-1]) for model in (self.model, off))
            if matches:
                self.assertGreater(on_p[ord("r")], off_p[ord("r")] + 0.4)
            else:
                np.testing.assert_allclose(on_p, off_p, atol=1e-9)

    def test_solver_costs_text_nothing_unless_a_sum_appears(self):
        plain = build(solver=False)
        for text, changed in ((b"The [[Roman]] army, in 1999, had == 5 == units; x=3 and y+2.", []),
                              (b"so 1+1=2 and 3+4=7.", [7, 17])):
            ids = [BOS, *text[:-1]]
            gap = np.abs(self.model.log_probs(ids) - plain.log_probs(ids))[np.arange(len(text)), list(text)]
            self.assertEqual(np.flatnonzero(gap > 1e-6).tolist(), changed)
            self.assertLess(gap.max() / np.log(2), 32)

    def test_equals_sign_in_markup_does_not_start_the_solver(self):
        for text in (b"== History ==", b"x+5=", b"width=30", b"+5=", b"5+="):
            self.assertLess(self.model.logits([BOS, *text])[-1, BOS:].max(), -30)


if __name__ == "__main__":
    unittest.main()
