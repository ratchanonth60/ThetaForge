from copy import deepcopy

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

def training_loader(dataset, batch_size, seed):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )


def train_model(model, dataset, epochs, batch_size, seed):
    device = next(model.parameters()).device
    loader = training_loader(dataset, batch_size, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    model.train()
    for _ in range(epochs):
        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
    model.eval()


def train_parents(make_model, dataset, device, seed, epochs, parent_epochs, batch_size):
    torch.manual_seed(seed)
    initial = make_model().to(device)
    train_model(initial, dataset, epochs, batch_size, seed)
    parents = [deepcopy(initial), deepcopy(initial)]
    for index, parent in enumerate(parents, start=1):
        train_model(parent, dataset, parent_epochs, batch_size, seed + index)
    return parents
