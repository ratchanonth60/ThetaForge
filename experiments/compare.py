"""Summarize paired, held-out results from matched wall-clock runs."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def summarize(reports):
    if len(reports) < 2:
        raise ValueError("Provide reports from at least two seeds")

    config = None
    rows = {}
    for report in reports:
        current = report["config"].copy()
        seed = current.pop("seed")
        if current.pop("pilot", False):
            raise ValueError(f"Seed {seed} is a pilot run without held-out results")
        if seed in rows:
            raise ValueError(f"Duplicate seed {seed}")
        seconds = current["search"]["seconds"]
        if seconds is None or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Seed {seed} requires a positive wall-clock budget")
        if config is None:
            config = current
        elif current != config:
            raise ValueError(f"Seed {seed} has a different experiment configuration")

        comparisons = {"latent_vs_weights": ("latent", "weights")}
        if current["search"]["hybrid_steps"]:
            comparisons["hybrid_vs_adamw"] = ("hybrid", "adamw")
        arms = {}
        differences = {}
        for name, (method, baseline) in comparisons.items():
            for arm in (method, baseline):
                result = report[arm]
                scores = result["test"]
                if not all(math.isfinite(scores[key]) for key in ("accuracy", "loss")):
                    raise ValueError(f"Seed {seed} has non-finite test metrics for {arm}")
                arms[arm] = {
                    "test": scores,
                    "candidate_evaluations_in_budget": result["candidate_evaluations_in_budget"],
                    "search_wall_seconds": result["search_wall_seconds"],
                }
            differences[name] = {
                "test_accuracy_delta_pp": 100 * (arms[method]["test"]["accuracy"] - arms[baseline]["test"]["accuracy"]),
                "test_loss_delta": arms[method]["test"]["loss"] - arms[baseline]["test"]["loss"],
            }
        rows[seed] = {"seed": seed, "arms": arms, "paired_differences": differences}

    return {
        "config": config,
        "runs": [rows[seed] for seed in sorted(rows)],
        "mean_paired_differences": {
            name: {
                metric: mean(row["paired_differences"][name][metric] for row in rows.values())
                for metric in ("test_accuracy_delta_pp", "test_loss_delta")
            }
            for name in comparisons
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path, help="report.json files for distinct seeds")
    args = parser.parse_args(argv)
    try:
        summary = summarize([json.loads(path.read_text(encoding="utf-8")) for path in args.reports])
        result = json.dumps(summary, indent=2, allow_nan=False)
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as error:
        parser.error(f"Cannot compare reports: {error}")
    print(result)


if __name__ == "__main__":
    main()
