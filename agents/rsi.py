"""Bounded proposal and evaluation rules for the two-round mutation experiment."""

import math
from statistics import mean

ARMS = ("latent", "weights", "hybrid", "adamw")


def propose(previous):
    if previous is None:
        return 0.05, 0.025
    if previous == "accept":
        return 0.025, 0.0125
    if previous == "reject":
        return 0.05, 0.10
    raise ValueError("No proposal after a stop")


def inspect_trial(report, seed, scale):
    config = report["config"]
    if (config["seed"] != seed or config["search"]["mutation_scale"] != scale
            or config["pilot"] is not True or "test" in report["dataset_sizes"]):
        raise ValueError("Unexpected trial configuration or test access")
    diagnostics = report["diagnostics"]
    change = diagnostics["hybrid_step"]["relative_latent_l2"]
    samples = diagnostics["mutation"]["samples"]
    if (not math.isfinite(change) or change <= 0
            or len(diagnostics["crossover_endpoints"]) != 2 or len(samples) != 8
            or any(not math.isfinite(row[key]) for row in samples
                   for key in ("latent_relative_weight_l2", "weights_relative_weight_l2"))):
        raise ValueError("Incomplete or invalid pilot diagnostics")
    parents = report["parents"]
    hashes = [p["reconstructed_sha256"] for p in parents]
    if len(hashes) != 2 or not all(hashes):
        raise ValueError("Missing starting networks")
    scores = [p[key] for p in parents for key in ("original_validation", "reconstructed_validation")]
    for name in ARMS:
        arm = report[name]
        if arm["candidate_evaluations_in_budget"] < 1 or "test" in arm:
            raise ValueError(f"{name} needs in-budget validation only")
        scores.append(arm["validation"])
    if not all(math.isfinite(s[key]) for s in scores for key in ("loss", "accuracy")):
        raise ValueError("Nonfinite validation score")
    return hashes, report["latent"]["validation"]["loss"]


def decide(pairs):
    if len(pairs) != 3:
        raise ValueError("Three paired trials required")
    deltas = [pair["delta"] for pair in pairs]
    average = mean(deltas)
    wins = sum(delta < 0 for delta in deltas)
    accept = wins >= 2 and (average <= -0.01 or math.isclose(average, -0.01, rel_tol=1e-12))
    return dict(mean_delta=average, wins=wins, decision="accept" if accept else "reject")
