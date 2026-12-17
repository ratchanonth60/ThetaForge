from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter

import torch

from .crossover import interpolate
from .mutation import gaussian_mutation
from .selection import Candidate, rank_by_fitness


@dataclass(frozen=True)
class SearchSettings:
    generations: int = 0
    seconds: float | None = None
    children: int = 4
    alpha: float = 0.5
    mutation_rate: float = 0.15
    mutation_scale: float = 0.05
    hybrid_steps: int = 0
    latent_lr: float = 0.01
    weights_lr: float = 0.001


class SearchBudget:
    def __init__(self, seconds):
        self.started = perf_counter()
        self.deadline = math.inf if seconds is None else self.started + seconds
        self.attempted = 0
        self.evaluations_started = 0
        self.completed = 0
        self.optimizer_steps = 0

    def has_time(self):
        return perf_counter() < self.deadline

    def evaluate(self, genome, weights, score):
        if not self.has_time():
            return None
        self.evaluations_started += 1
        validation = score(weights)
        if perf_counter() > self.deadline:
            return None
        self.completed += 1
        if math.isfinite(validation.loss):
            return Candidate(genome, weights, validation)
        return None

    def report(self, history):
        return {
            "candidate_proposals_started": self.attempted,
            "candidate_evaluations_started": self.evaluations_started,
            "candidate_evaluations_in_budget": self.completed,
            "optimizer_steps": self.optimizer_steps,
            "search_wall_seconds": perf_counter() - self.started,
            "history": history,
        }


def breed(parent_a, parent_b, settings, rng):
    mixed = interpolate(parent_a, parent_b, settings.alpha)
    return gaussian_mutation(mixed, settings.mutation_rate, settings.mutation_scale, rng)


def evolve(parents, decode, score, settings, seed, refine=None):
    rng = torch.Generator().manual_seed(seed)
    population = rank_by_fitness(parents)
    history = [dict(generation=0, validation_loss=population[0].validation.loss)]
    generation = 0
    budget = SearchBudget(settings.seconds)
    limit = settings.generations if settings.seconds is None else math.inf
    while generation < limit and budget.has_time():
        generation += 1
        eligible = []
        for _ in range(settings.children):
            if not budget.has_time():
                break
            budget.attempted += 1
            genome = breed(population[0].genome, population[1].genome, settings, rng)
            if refine is not None:
                genome = refine(genome, budget)
            if genome is None or not budget.has_time():
                break
            candidate = budget.evaluate(genome, decode(genome), score)
            if candidate is not None:
                eligible.append(candidate)
        population = rank_by_fitness([*population, *eligible])[:2]
        history.append(dict(generation=generation, validation_loss=population[0].validation.loss))

    return population[0], budget.report(history)
