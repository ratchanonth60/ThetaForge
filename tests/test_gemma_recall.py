import unittest
from types import SimpleNamespace

import torch
from torch import nn

from experiments.gemma_recall import LETTERS, cases, compare, edit_heads, lookup, select, summarize


class RecallTest(unittest.TestCase):
    def test_lookup_is_unambiguous_and_follows_a_swap(self):
        rows = list(cases(41, 32))
        self.assertEqual(rows, list(cases(41, 32)))
        self.assertEqual(len(rows), 32 * 2 * 2 * 2)
        self.assertEqual(len({r["prompt"] for r in rows}), len(rows))
        for first, second in zip(rows[::2], rows[1::2]):
            self.assertNotEqual(first["answer"], second["answer"])
            self.assertEqual(first["key"], second["key"])
            for row in (first, second):
                lines = row["prompt"].splitlines()
                pairs = dict(line.split(" = ") for line in lines if " = " in line)
                self.assertEqual(len(pairs), 16)
                self.assertEqual(len(set(pairs.values())), 16)
                self.assertEqual(pairs[row["key"]], row["answer"])
                same_number = [key for key in pairs if key[3:] == row["key"][3:]]
                self.assertEqual(len(same_number), 1 if row["table"] < 16 else 2)
                self.assertIn(row["key"], lines[-2])
                self.assertTrue(lines[-1].endswith(":"))

    def test_summary_counts_both_versions_and_pairs_whole_tables(self):
        base = [dict(target=i, choice=i, prediction=i, nll=0.5) for i in range(16)]
        edited = [r.copy() for r in base]
        for i in range(8):
            edited[i]["choice"] = -1
        edited[8]["prediction"] = -1
        summary = summarize(edited)
        self.assertEqual(summary["both"], 4)
        self.assertEqual(summary["exact"], 15)
        gap = compare(edited, base)
        self.assertEqual(gap["both"]["delta_pp"], -50)
        self.assertEqual(gap["both"]["interval_pp"], [-100, 0])
        self.assertEqual(gap["exact"]["broken"], 1)
        with self.assertRaises(ValueError):
            compare(edited[::-1], base)

    def test_full_vocabulary_and_constrained_ties_are_distinguishable(self):
        class Tokenizer:
            def encode(self, word, **kwargs):
                return [16 - LETTERS.index(word.strip())]

            def __call__(self, prompts, **kwargs):
                self.prompts = prompts
                ids = torch.arange(17).expand(2, -1)
                return SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))

        class Model:
            model = SimpleNamespace(language_model=SimpleNamespace(
                embed_tokens=nn.Embedding(18, 2), config=SimpleNamespace(sliding_window=512)))

            def __call__(self, input_ids, attention_mask, use_cache, logits_to_keep):
                logits = torch.zeros(2, 1, 18)
                logits[:, 0, [3, 16]] = 1
                logits[0, 0, 17] = 2
                return SimpleNamespace(logits=logits)

        tokenizer = Tokenizer()
        batch = list(cases(41, 1))[:2]
        results, _ = lookup(Model(), tokenizer, batch)
        self.assertEqual(tokenizer.prompts, [r["prompt"] for r in batch])
        self.assertEqual([r["prediction"] for r in results], [17, 3])
        self.assertEqual([r["choice"] for r in results], [16, 16])
        self.assertEqual(results[0]["ties"], [16, 3])

    def test_validation_requires_recall_gain_and_language_preservation(self):
        original = dict(scores=dict(both=8, choice=18, exact=14),
                        language={"en": {"nll": 3.0}, "th": {"nll": 4.0}})
        patch = dict(scores=dict(both=9, choice=18, exact=14),
                     language={"en": {"nll": 3.02}, "th": {"nll": 4.0}},
                     vs_original={"both": {"interval_pp": [0.1, 5.0]}})
        arms = dict(original=original, neighbor=original, patch=patch)
        self.assertEqual(select(arms)["selected"], "patch")
        for obj, field, value in [(patch["scores"], "exact", 13), (patch["scores"], "choice", 17),
                                  (patch["scores"], "both", 8), (patch["language"]["th"], "nll", 4.03),
                                  (patch["vs_original"]["both"], "interval_pp", [0, 6])]:
            saved = obj[field]
            obj[field] = value
            self.assertEqual(select(arms)["selected"], "original")
            obj[field] = saved

    def test_edit_is_column_local_and_reversible_on_error(self):
        text = nn.Module()
        text.config = SimpleNamespace(num_attention_heads=2)
        text.layers = nn.ModuleList([nn.Module(), nn.Module()])
        text.frozen = nn.Embedding(2000, 10)
        for layer, width in zip(text.layers, (2, 4)):
            layer.self_attn = nn.Module()
            layer.self_attn.head_dim = width
            layer.self_attn.o_proj = nn.Linear(width * 2, 3, bias=False, dtype=torch.bfloat16)
            nn.init.constant_(layer.self_attn.o_proj.weight, 1)
        text.requires_grad_(False)
        original = {k: v.clone() for k, v in text.state_dict().items()}
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with edit_heads(text, [(0, 1), (1, 0)], 1.5) as stats:
                self.assertEqual(stats["changed"], 18)
                self.assertEqual(text.layers[0].self_attn.o_proj.weight[0].tolist(), [1, 1, 1.5, 1.5])
                self.assertEqual(text.layers[1].self_attn.o_proj.weight[0].tolist(), [1.5] * 4 + [1] * 4)
                raise RuntimeError("abort")
        for heads, gain in [([(0, 0), (0, 0)], 1.5), ([(0, 2)], 1.5), ([(1, -1)], 1.5),
                            ([(0, 1)], float("nan")), ([(1, 1), (1, 0)], 1.5)]:
            with self.assertRaises(ValueError), edit_heads(text, heads, gain):
                self.fail("invalid edit entered the context")
        for name, value in text.state_dict().items():
            self.assertTrue(torch.equal(value, original[name]))
