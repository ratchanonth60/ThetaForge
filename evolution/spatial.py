"""Add a small linear correction to frozen logits using existing or spatial features."""

import math

import torch
from torch.nn import functional as F


PENALTIES = (0.001, 0.01, 0.1)
MAX_ITER = 35


@torch.no_grad()
def spatial_inputs(maps, head):
    """Return unchanged logits, 32 means plus 768 spatial contrasts, and a center shift."""
    if maps.ndim != 4 or maps.shape[1:] != (32, 15, 15) or head.in_features != 32:
        raise ValueError("Expected 32 final SmallCNN maps of size 15 × 15")
    pooled = F.adaptive_avg_pool2d(maps, 1).flatten(1)
    grid = F.avg_pool2d(maps, 3, 3)
    # Separable DCT-II. Index zero is constant and duplicates the pooled feature.
    i = torch.arange(5, device=grid.device, dtype=grid.dtype)
    basis = torch.cos(torch.pi / 5 * (i + 0.5) * i[:, None])
    ac = (basis @ grid @ basis.T).flatten(2)[:, :, 1:].flatten(1)
    center = grid[:, :, 1:4, 1:4].mean((2, 3))
    return head(pooled), torch.cat((pooled, ac), 1), F.linear(center - pooled, head.weight)


def _standardize(features):
    if features.size(1) == 0:  # The bias-only control has no columns to normalize.
        return features, features.new_empty(0), features.new_empty(0)
    mean = features.mean(0)
    std = features.std(0).clamp_min(1e-5)
    return (features - mean) / std, mean, std


@torch.no_grad()
def rank_columns(features, logits, labels, count):
    """Greedily add columns explaining errors left by the previous selections."""
    if not 1 <= count <= features.size(1) or len(features) < 2:
        raise ValueError("Invalid number of columns or training examples")
    x, _, _ = _standardize(features)
    residual = F.one_hot(labels, logits.size(1)) - logits.softmax(1)
    gram = x.T @ x / len(x)
    gram.diagonal().add_(0.01)
    cross = x.T @ residual / len(x)
    if not (torch.isfinite(gram).all() and torch.isfinite(cross).all()):
        raise ValueError("Non-finite training measurements")
    chosen = []
    for _ in range(count):
        score = cross.square().sum(1) / gram.diagonal().clamp_min(1e-6)
        score[chosen] = -1
        j = int(score.argmax())
        chosen.append(j)
        # Residualize both matrices without rescanning the training images.
        row = gram[j].clone()
        coefficient = (row / row[j])[:, None]
        cross -= coefficient * cross[j].clone()
        gram -= coefficient * row
    return torch.tensor(chosen, dtype=torch.long)


def _check_columns(columns, width):
    if (columns.ndim != 1 or columns.dtype != torch.long
            or (columns < 0).any() or (columns >= width).any()
            or len(columns.unique()) != len(columns)):
        raise ValueError("Expected distinct, in-range column indices")


def fit_edit(features, logits, labels, columns, penalty):
    """Fit only the correction. Fold normalization into raw-feature coefficients."""
    _check_columns(columns, features.size(1))
    if not math.isfinite(penalty) or penalty <= 0 or len(features) < 2:
        raise ValueError("A positive finite penalty and at least two examples are required")
    z = logits.detach()
    x, mean, std = _standardize(features.detach()[:, columns])
    x = torch.cat((x, x.new_ones(len(x), 1)), 1)
    weights = x.new_zeros((x.size(1), z.size(1)), requires_grad=True)
    solver = torch.optim.LBFGS([weights], max_iter=MAX_ITER)

    def closure():
        solver.zero_grad()
        loss = F.cross_entropy(z + x @ weights, labels)
        objective = loss + (penalty / 2) * weights[:-1].square().sum()
        if not torch.isfinite(objective):
            raise ValueError("Non-finite readout objective")
        objective.backward()
        return objective

    solver.step(closure)
    with torch.no_grad():
        weight = weights[:-1].T / std
        bias = weights[-1] - weight @ mean
    return {"columns": columns.clone(), "weight": weight.contiguous(), "bias": bias}


@torch.no_grad()
def apply_edit(logits, features, edit, center=None):
    """Apply an exported edit or return the unchanged source when selection vetoed it."""
    if edit is None:
        return logits
    if set(edit) == {"gain"}:
        if center is None or center.shape != logits.shape or edit["gain"].ndim:
            raise ValueError("A center edit needs a scalar and one shift per logit")
        out = logits + center * edit["gain"]
    else:
        if set(edit) != {"columns", "weight", "bias"}:
            raise ValueError("Unknown readout edit")
        columns = edit["columns"]
        _check_columns(columns, features.size(1))
        if (edit["weight"].shape != (logits.size(1), len(columns))
                or edit["bias"].shape != (logits.size(1),)):
            raise ValueError("Readout shape does not match the source")
        out = logits + F.linear(features[:, columns], edit["weight"], edit["bias"])
    if not torch.isfinite(out).all():
        raise ValueError("Non-finite corrected logits")
    return out


def preserve_confident(logits, corrected):
    """Keep source predictions exactly when source confidence reaches 90%."""
    keep = logits.softmax(1).amax(1, keepdim=True) >= 0.90
    return torch.where(keep, logits, corrected)
