"""Sparse, validation-selected edits to a frozen classifier."""

from copy import deepcopy
import math

import torch
from torch.nn import functional as F


SHIFTS = (-0.5, -0.25, -0.125, -0.0625, 0.0625, 0.125, 0.25, 0.5)
GAINS = tuple(1 + shift for shift in SHIFTS)


def _scores(logits, labels, split):
    losses = F.cross_entropy(logits, labels, reduction="none")
    if not torch.isfinite(losses).all():
        raise ValueError("Non-finite classification loss")
    return {
        "loss": losses.mean().item(),
        "accuracy": (logits.argmax(1) == labels).sum().item() / len(labels),
        "selection_loss": losses[:split].mean().item(),
        "check_loss": losses[split:].mean().item(),
    }


def _baseline(head, features, labels):
    split = len(labels) * 3 // 5
    if not split or features.shape != (len(labels), head.in_features):
        raise ValueError("Expected aligned validation features and at least two labels")
    logits = head(features)
    return logits, split, {
        "original": _scores(logits, labels, split),
        "selection_size": split, "check_size": len(labels) - split,
    }


def _improves(before, after):
    return (after["selection_loss"] < before["selection_loss"]
            and after["check_loss"] < before["check_loss"]
            and after["accuracy"] >= before["accuracy"])


def _best_channel(candidates, labels):
    def loss(pair):
        value = F.cross_entropy(pair[0], labels).item()
        if not math.isfinite(value):
            raise ValueError("Non-finite channel loss")
        return value

    return min(candidates, key=loss)[1]


@torch.inference_mode()
def edit_readout(head, features, labels, *, channels=None):
    """Adjust class biases, then check a gain on one of the eligible channels."""
    channels = range(head.in_features) if channels is None else tuple(channels)
    if (not channels or any(type(i) is not int or not 0 <= i < head.in_features for i in channels)
            or len(set(channels)) != len(channels)):
        raise ValueError("Provide distinct, valid readout channel indices")
    result = deepcopy(head).eval().requires_grad_(False)
    logits, split, steps = _baseline(result, features, labels)
    current = steps["original"]

    # One prior correction for balanced CIFAR-10. Work in log space to avoid log(0).
    log_probs = logits[:split].double().log_softmax(1)
    offset = (math.log(split / head.out_features) - log_probs.logsumexp(0)).to(logits)
    bias = result.bias + offset
    proposal = _scores(F.linear(features, result.weight, bias), labels, split)
    accepted = _improves(current, proposal)
    steps["bias"] = dict(accepted=accepted, offset=offset.tolist(), validation=proposal)
    if accepted:
        result.bias.copy_(bias)
        current = proposal

    def candidates():
        for index in channels:
            for gain in GAINS:
                weight = result.weight.clone()
                weight[:, index].mul_(gain)
                yield F.linear(features[:split], weight, result.bias), (weight, index, gain)

    weight, channel, factor = _best_channel(candidates(), labels[:split])
    proposal = _scores(F.linear(features, weight, result.bias), labels, split)
    accepted = _improves(current, proposal)
    steps["channel"] = dict(accepted=accepted, index=channel, gain=factor, validation=proposal)
    if accepted:
        result.weight.copy_(weight)
    steps["selected"] = proposal if accepted else current
    return result, steps


@torch.inference_mode()
def edit_threshold(conv, head, activations, labels):
    """Move the ReLU threshold for one last-convolution channel via its shared bias."""
    if activations.ndim != 4 or activations.size(1) != conv.out_channels:
        raise ValueError("Expected one pre-ReLU activation map per convolution channel")
    result = deepcopy(conv).eval().requires_grad_(False)
    features = activations.relu().mean(dim=(-2, -1))
    _, split, steps = _baseline(head, features, labels)

    # The rest of SmallCNN just pools these channels and applies the linear head.
    # Recompute the affected channel only, holding the other 31 features fixed.
    def candidates():
        for index in range(conv.out_channels):
            values = activations[:split, index]
            spread = values.std(unbiased=False)
            for shift in SHIFTS:
                bias = conv.bias[index] + shift * spread
                delta = bias - conv.bias[index]
                changed = features[:split].clone()
                changed[:, index] = (values + delta).relu().mean(dim=(-2, -1))
                yield head(changed), (index, shift, bias)

    index, shift, bias = _best_channel(candidates(), labels[:split])
    delta = bias - conv.bias[index]
    features[:, index] = (activations[:, index] + delta).relu().mean(dim=(-2, -1))
    proposal = _scores(head(features), labels, split)
    accepted = _improves(steps["original"], proposal)
    steps["channel"] = dict(accepted=accepted, index=index, shift_sd=shift,
                            old_bias=conv.bias[index].item(), new_bias=bias.item(), validation=proposal)
    if accepted:
        result.bias[index] = bias
    steps["selected"] = proposal if accepted else steps["original"]
    return result, steps
