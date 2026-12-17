from dataclasses import replace
from time import perf_counter

import torch

from core.latent_space import relative_l2, weight_genome
from evolution.population import SearchBudget, breed
from evolution.selection import rank_by_fitness
from optimizers.latent_adam import latent_refiner


def run_diagnostics(decoder, latent_parents, raw_parents, model, batches, search, seed):
    started = perf_counter()
    endpoints = []
    endpoint_settings = replace(search, mutation_rate=0)
    rng = torch.Generator().manual_seed(seed)
    first, second = latent_parents
    tolerances = dict(rtol=1e-5, atol=1e-7)
    for alpha, parent_index in ((1, 0), (0, 1)):
        parent = latent_parents[parent_index]
        genome = breed(first.genome, second.genome, replace(endpoint_settings, alpha=alpha), rng)
        decoded = decoder.decode(genome)
        try:
            torch.testing.assert_close(decoded, parent.weights, **tolerances)
        except AssertionError as error:
            raise ValueError(f"Crossover alpha={alpha} failed for parent {parent_index}: {error}") from error
        reference = raw_parents[parent_index].genome
        endpoints.append(dict(
            alpha=alpha, parent_index=parent_index,
            relative_weight_l2=relative_l2(reference, weight_genome(decoded, parent.weights)),
        ))

    ranked = rank_by_fitness(latent_parents)
    parent_index = 0 if ranked[0] is first else 1
    latent_parent, latent_other = ranked
    weight_parent, weight_other = raw_parents[parent_index], raw_parents[1 - parent_index]
    names = tuple(weight_parent.weights)
    latent_rng = torch.Generator().manual_seed(seed)
    weight_rng = torch.Generator().manual_seed(seed)
    mutation_settings = replace(search, alpha=1)
    mutations = []
    for _ in range(8):
        latent_child = breed(latent_parent.genome, latent_other.genome, mutation_settings, latent_rng)
        weight_child = breed(weight_parent.genome, weight_other.genome, mutation_settings, weight_rng)
        decoded = weight_genome(decoder.decode(latent_child), names)
        mutations.append(dict(
            latent_relative_weight_l2=relative_l2(weight_parent.genome, decoded),
            weights_relative_weight_l2=relative_l2(weight_parent.genome, weight_child),
        ))

    step_budget = SearchBudget(None)
    refine = latent_refiner(
        model, decoder.differentiable, batches, replace(search, hybrid_steps=1),
        check_gradients=True,
    )
    refined = refine(latent_parent.genome, step_budget)
    latent_change = relative_l2(latent_parent.genome, refined)
    if latent_change is None or latent_change == 0:
        raise ValueError("Pilot AdamW step did not produce a finite nonzero relative latent change")

    return {
        "crossover_tolerances": tolerances,
        "crossover_endpoints": endpoints,
        "mutation": {"parent_index": parent_index, "samples": mutations},
        "hybrid_step": {"relative_latent_l2": latent_change},
        "diagnostics_wall_seconds": perf_counter() - started,
    }
