"""Compatibility imports for the original CIFAR-10 benchmark module."""

from agents.architect import train_model
from agents.evaluator import Scores, evaluate
from benchmarks.cifar10 import SmallCNN
from benchmarks.cifar10 import load_datasets as cifar10_datasets

__all__ = ["Scores", "SmallCNN", "cifar10_datasets", "evaluate", "train_model"]
