import unittest

from experiments.gemma_single_head import (
    CAPITALS,
    COLORS,
    color_transfer_cases,
    select_single,
    state_update_cases,
    two_hop_cases,
    world_fact_cases,
)


class SingleHeadSuiteTest(unittest.TestCase):
    def test_color_transfer_cases_cover_five_languages_and_swaps(self):
        rows = list(color_transfer_cases(seed=11, scenarios=2))
        self.assertEqual(len(rows), 2 * 5 * 2 * 2)
        self.assertEqual(len({r["prompt"] for r in rows}), len(rows))
        self.assertEqual({r["lang"] for r in rows}, {"en", "th", "ja", "ko", "es"})
        for first, second in zip(rows[::2], rows[1::2]):
            self.assertEqual(first["person"], second["person"])
            self.assertNotEqual(first["answer"], second["answer"])
            self.assertIn(first["answer"], COLORS)
            self.assertIn(second["answer"], COLORS)

    def test_state_update_swaps_stale_and_current_values(self):
        rows = list(state_update_cases(seed=12, scenarios=2))
        self.assertEqual(len(rows), 2 * 3 * 2)
        for first, second in zip(rows[::2], rows[1::2]):
            self.assertEqual(first["person"], second["person"])
            self.assertEqual(first["answer"], second["stale"])
            self.assertEqual(first["stale"], second["answer"])
            self.assertNotEqual(first["answer"], first["stale"])

    def test_two_hop_cases_swap_second_hop_color(self):
        rows = list(two_hop_cases(seed=13, scenarios=2))
        self.assertEqual(len(rows), 2 * 3 * 2)
        for first, second in zip(rows[::2], rows[1::2]):
            self.assertEqual(first["person"], second["person"])
            self.assertEqual(first["bridge"], second["bridge"])
            self.assertNotEqual(first["answer"], second["answer"])
            self.assertIn(first["bridge"], first["prompt"])

    def test_world_fact_cases_override_real_capital(self):
        param, ovr = world_fact_cases(seed=14)
        self.assertEqual(len(param), len(CAPITALS))
        self.assertEqual(len(ovr), len(CAPITALS) * 2 * 2)
        for first, second in zip(ovr[::2], ovr[1::2]):
            self.assertEqual(first["country"], second["country"])
            self.assertNotEqual(first["answer"], first["true_capital"])
            self.assertNotEqual(second["answer"], second["true_capital"])
            self.assertNotEqual(first["answer"], second["answer"])

    def test_select_single_enforces_all_seven_checks(self):
        def mk_arm(both, ko, es, upd, param, wt, wt_far, ci_lo=None):
            arm = dict(
                colors=dict(
                    scores=dict(both=both),
                    by_lang={"ko": dict(both=ko), "es": dict(both=es)},
                ),
                updates=dict(scores=dict(both=upd)),
                facts=dict(parametric=dict(choice=param)),
                wikitext=dict(nll=wt, nll_far=wt_far),
            )
            if ci_lo is not None:
                arm["colors"]["vs_original"] = {"both": {"interval_pp": [ci_lo, 9.0]}}
            return arm

        arms = dict(
            original=mk_arm(120, 20, 25, 40, 16, 2.5, 2.4),
            neighbor=mk_arm(115, 19, 24, 38, 16, 2.5, 2.4, -4.0),
            single=mk_arm(135, 22, 26, 40, 16, 2.51, 2.41, 2.0),
        )
        self.assertTrue(select_single(arms)["passed"])
        arms["single"]["updates"]["scores"]["both"] = 39
        self.assertFalse(select_single(arms)["passed"])
        arms["single"]["updates"]["scores"]["both"] = 40
        arms["single"]["wikitext"]["nll_far"] = 2.43
        self.assertFalse(select_single(arms)["passed"])
