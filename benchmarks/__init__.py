"""Benchmark datasets and neural network architectures."""

from importlib import import_module

BENCHMARKS = ("cifar10", "mnist", "transformer")


def load_benchmark(name):
    if name not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {name}")
    return import_module(f"benchmarks.{name}")


def split_dataset(training, test, validation_size):
    import torch
    from torch.utils.data import random_split

    train, validation = random_split(
        training, [len(training) - validation_size, validation_size],
        generator=torch.Generator().manual_seed(2026),
    )
    return train, validation, test
