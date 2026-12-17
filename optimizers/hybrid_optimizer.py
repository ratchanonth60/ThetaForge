from __future__ import annotations

import math
from copy import deepcopy

import torch

from agents.architect import training_loader
from evolution.population import SearchBudget, evolve
from evolution.selection import rank_by_fitness

from .latent_adam import adamw_step, latent_refiner


def training_batches(dataset, batch_size, seed):
    loader = training_loader(dataset, batch_size, seed)
    while True:
        yield from loader


def hybrid_search(parents, decoder, model, batches, score, settings, seed):
    polish = latent_refiner(model, decoder.differentiable, batches, settings)
    return evolve(parents, decoder.decode, score, settings, seed, refine=polish)


def adamw_search(parents, model, batches, score, settings):
    budget = SearchBudget(settings.seconds)
    parents = rank_by_fitness(parents)
    best = parents[0]
    history = [dict(validation_checks=0, validation_loss=best.validation.loss)]
    models = [deepcopy(model).train() for _ in parents]
    device = next(model.parameters()).device
    for network, parent in zip(models, parents):
        network.load_state_dict(parent.weights)
    optimizers = [torch.optim.AdamW(network.parameters(), lr=settings.weights_lr) for network in models]
    limit = settings.generations * settings.children if settings.seconds is None else math.inf
    while budget.attempted < limit and budget.has_time():
        index = budget.attempted % len(models)
        network, optimizer = models[index], optimizers[index]
        budget.attempted += 1
        for _ in range(settings.hybrid_steps):
            if not budget.has_time():
                break
            adamw_step(network, optimizer, next(batches), device)
            budget.optimizer_steps += 1
        if not budget.has_time():
            break
        weights = {name: value.detach().cpu().clone() for name, value in network.state_dict().items()}
        candidate = budget.evaluate(tuple(weights.values()), weights, score)
        if candidate is not None and candidate.validation.loss < best.validation.loss:
            best = candidate
        history.append(dict(validation_checks=budget.completed, validation_loss=best.validation.loss))
    return best, budget.report(history)
