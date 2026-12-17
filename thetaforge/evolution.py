"""Compatibility imports for the original evolution module."""

from core.latent_space import Genome, Weights
from evolution.population import SearchSettings, breed, evolve
from evolution.selection import Candidate

__all__ = ["Candidate", "Genome", "SearchSettings", "Weights", "breed", "evolve"]
