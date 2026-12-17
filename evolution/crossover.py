import torch


def interpolate(parent_a, parent_b, alpha):
    if [part.shape for part in parent_a] != [part.shape for part in parent_b]:
        raise ValueError("Crossover requires matching genome layouts")
    return tuple(torch.lerp(b, a, alpha) for a, b in zip(parent_a, parent_b))
