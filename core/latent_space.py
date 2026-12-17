import math

import torch

Genome = tuple[torch.Tensor, ...]
Weights = dict[str, torch.Tensor]


def latent_genome(encoded):
    return tuple(latent.detach().cpu() for latent in encoded.latents)


def weight_genome(weights, names):
    return tuple(weights[name].detach().cpu() for name in names)


def relative_l2(reference, candidate):
    if len(reference) != len(candidate):
        raise ValueError("Relative L2 requires matching tensor layouts")
    error_squared = norm_squared = 0.0
    for expected, actual in zip(reference, candidate):
        expected = expected.double()
        error_squared += (actual.double() - expected).square().sum().item()
        norm_squared += expected.square().sum().item()
    if norm_squared == 0:
        return 0.0 if error_squared == 0 else None
    value = math.sqrt(error_squared / norm_squared)
    return value if math.isfinite(value) else None
