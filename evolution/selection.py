from dataclasses import dataclass

from agents.evaluator import Scores
from core.latent_space import Genome, Weights


@dataclass
class Candidate:
    genome: Genome
    weights: Weights
    validation: Scores


def rank_by_fitness(candidates):
    return sorted(candidates, key=lambda candidate: candidate.validation.loss)
