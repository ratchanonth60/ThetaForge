import torch


def gaussian_mutation(genome, rate, scale, rng):
    if not rate or not scale:
        return genome

    child = []
    for tensor in genome:
        mask = torch.rand(tensor.shape, generator=rng, device=tensor.device) < rate
        noise = torch.randn(tensor.shape, generator=rng, device=tensor.device, dtype=tensor.dtype)
        sigma = scale * tensor.square().mean().sqrt()
        child.append(tensor + sigma * noise * mask)
    return tuple(child)
