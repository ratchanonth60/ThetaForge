from unittest import TestCase

from experiments.compare import summarize


def report(seed, latent_accuracy, weight_accuracy, seconds=120):
    return {
        "config": {
            "seed": seed, "revision": "fixture", "search": {"seconds": seconds, "hybrid_steps": 0},
        },
        "latent": {
            "test": {"accuracy": latent_accuracy, "loss": 0.9},
            "candidate_evaluations_in_budget": 3,
            "search_wall_seconds": 121,
        },
        "weights": {
            "test": {"accuracy": weight_accuracy, "loss": 1.0},
            "candidate_evaluations_in_budget": 10,
            "search_wall_seconds": 120,
        },
    }


class CompareTest(TestCase):
    def test_pairs_accuracy_and_candidate_counts_by_seed(self):
        summary = summarize([report(2003, 0.625, 0.75), report(2002, 0.75, 0.5)])
        first, second = summary["runs"]
        self.assertEqual(first["seed"], 2002)
        self.assertEqual(first["paired_differences"]["latent_vs_weights"]["test_accuracy_delta_pp"], 25)
        self.assertEqual(second["paired_differences"]["latent_vs_weights"]["test_accuracy_delta_pp"], -12.5)
        self.assertEqual(second["arms"]["latent"]["candidate_evaluations_in_budget"], 3)
        self.assertEqual(summary["mean_paired_differences"]["latent_vs_weights"]["test_accuracy_delta_pp"], 6.25)

    def test_rejects_mismatched_budgets_duplicate_seeds_and_pilots(self):
        baseline = report(2002, 0.75, 0.5)
        with self.assertRaisesRegex(ValueError, "different experiment configuration"):
            summarize([baseline, report(2003, 0.75, 0.5, seconds=60)])
        with self.assertRaisesRegex(ValueError, "Duplicate seed"):
            summarize([baseline, baseline])
        pilot = report(2001, 0.75, 0.5)
        pilot["config"]["pilot"] = True
        with self.assertRaisesRegex(ValueError, "pilot run"):
            summarize([baseline, pilot])
