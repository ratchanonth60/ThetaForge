from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Scores:
    loss: float
    accuracy: float


@torch.inference_mode()
def evaluate(model, loader):
    device = next(model.parameters()).device
    model.eval()
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    count = 0
    for images, labels in loader:
        labels = labels.to(device)
        logits = model(images.to(device))
        total_loss += F.cross_entropy(logits, labels, reduction="sum")
        correct += (logits.argmax(dim=1) == labels).sum()
        count += labels.numel()
    return Scores(total_loss.item() / count, correct.item() / count)
