import json
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from experiments.gemma_transfer import (
    CITIES,
    LONG_CONTEXT,
    compare_by_scenario,
    lookup_cities,
    parse_city,
    repeated_ngram_rate,
    select_transfer,
    transfer_cases,
)


class TransferTest(unittest.TestCase):
    def test_transfer_cases_cover_formats_languages_and_swaps(self):
        rows = list(transfer_cases(seed=17, scenarios=4))
        self.assertEqual(len(rows), 4 * 2 * 2 * 3 * 2)
        self.assertEqual(len({r["prompt"] for r in rows}), len(rows))
        for first, second in zip(rows[::2], rows[1::2]):
            self.assertEqual(first["scenario"], second["scenario"])
            self.assertEqual(first["fmt"], second["fmt"])
            self.assertEqual(first["lang"], second["lang"])
            self.assertEqual(first["distance"], second["distance"])
            self.assertEqual(first["person"], second["person"])
            self.assertNotEqual(first["answer"], second["answer"])
            self.assertFalse(first["swapped"])
            self.assertTrue(second["swapped"])
            for row in (first, second):
                self.assertIn(row["person"], row["prompt"].splitlines()[-2])
                self.assertIn(row["answer"], row["prompt"])
                self.assertTrue(row["prompt"].endswith(":"))

    def test_lookup_cities_combines_spaced_and_bare_token_probs(self):
        class Tokenizer:
            def encode(self, word, **kwargs):
                if word.startswith(" "):
                    return [10 + CITIES.index(word[1:])]
                return [30 + CITIES.index(word)]

            def __call__(self, prompts, **kwargs):
                # Put spaced token of first city at index 0, bare token of second at index 1.
                ids = []
                for p in prompts:
                    row_ids = [1] * 6
                    for idx, city in enumerate(CITIES):
                        if city in p:
                            row_ids.append(30 + idx if "{" in p else 10 + idx)
                    ids.append(row_ids)
                width = max(len(r) for r in ids)
                padded = [[0] * (width - len(r)) + r for r in ids]
                return SimpleNamespace(
                    input_ids=torch.tensor(padded),
                    attention_mask=torch.ones(len(ids), width, dtype=torch.long),
                )

        class Model:
            model = SimpleNamespace(language_model=SimpleNamespace(
                embed_tokens=nn.Embedding(60, 2), config=SimpleNamespace(sliding_window=512)))

            def __call__(self, input_ids, attention_mask, use_cache, logits_to_keep):
                logits = torch.full((input_ids.shape[0], 1, 60), -10.0)
                # Bare token of CITIES[0] (id 30) wins on row 0; spaced token of CITIES[1] (id 11) wins on row 1.
                logits[0, 0, 30] = 5.0
                logits[1, 0, 11] = 5.0
                return SimpleNamespace(logits=logits)

        rows = [
            dict(prompt='{"person": "A", "city": "Paris"}\nCity:', answer="Paris", distance="near"),
            dict(prompt="A is moving to Tokyo on Friday.\nCity:", answer="Tokyo", distance="near"),
        ]
        res = lookup_cities(Model(), Tokenizer(), rows)
        self.assertTrue(res[0]["exact"])
        self.assertEqual(res[0]["choice"], 0)
        self.assertTrue(res[1]["exact"])
        self.assertEqual(res[1]["choice"], 1)

    def test_parse_city_and_repetition_rate(self):
        self.assertEqual(parse_city(" Paris\nNotes about Tokyo", first_line_only=True), "Paris")
        self.assertEqual(parse_city("\nเมืองของ Niran คือ Vienna ครับ", first_line_only=True), "Vienna")
        self.assertIsNone(parse_city("Parisian cafe", first_line_only=True))
        self.assertEqual(repeated_ngram_rate([1, 2, 3, 4, 5, 6], 4), 0.0)
        self.assertGreater(repeated_ngram_rate([1, 2, 3, 4] * 4, 4), 0.5)

    def test_long_context_jsonl_structure(self):
        rows = [json.loads(line) for line in LONG_CONTEXT.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 24)
        for lang in ("en", "th", "ja"):
            self.assertEqual(sum(r["lang"] == lang for r in rows), 8)

    def test_select_transfer_checks_all_conditions(self):
        def mk_lc(v):
            return {"languages": {lang: {"nll": v, "nll_far": v} for lang in ("en", "th", "ja")}}

        base = dict(scores=dict(both=100), groups={"lang_ja": dict(both=30)}, long_context=mk_lc(2.5))
        neighbor = dict(scores=dict(both=95), groups={"lang_ja": dict(both=28)}, long_context=mk_lc(2.5))
        patch = dict(
            scores=dict(both=115),
            groups={"lang_ja": dict(both=32)},
            long_context=mk_lc(2.51),
            vs_original={"both": {"interval_pp": [1.5, 6.0]}},
        )
        arms = dict(original=base, neighbor=neighbor, patch=patch)
        self.assertTrue(select_transfer(arms)["passed"])

        patch["long_context"]["languages"]["th"]["nll_far"] = 2.53
        self.assertFalse(select_transfer(arms)["passed"])
        patch["long_context"]["languages"]["th"]["nll_far"] = 2.51
        patch["groups"]["lang_ja"]["both"] = 29
        self.assertFalse(select_transfer(arms)["passed"])

    def test_compare_by_scenario_pairs_clusters(self):
        base = [dict(exact=True, target=0, choice=0, space_choice=0, nll=0.2) for _ in range(8)]
        edited = [dict(r) for r in base]
        edited[0]["choice"] = 1
        edited[1]["choice"] = 1
        gap = compare_by_scenario(edited, base, scenarios=2)
        self.assertEqual(gap["both"]["delta_pp"], -25.0)
        self.assertEqual(gap["both"]["broken"], 1)
