from __future__ import annotations

from torch import nn

from . import split_dataset


class SmallCNN(nn.Module):
    """The CIFAR-10 CNN from Weight Space Labs' Theta training demo."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding="same"),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 10),
        )

    def forward(self, images):
        return self.fc(images)


def build_model():
    return SmallCNN()


def _dataset(root, *, train):
    from torchvision import datasets, transforms

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    return datasets.CIFAR10(root, train=train, download=True, transform=transform)


def load_test(root):
    return _dataset(root, train=False)


def load_cifar101(root):
    """Load raw CIFAR-10.1 v6 RGB images and labels in the published order."""
    from hashlib import sha256
    from io import BytesIO
    from pathlib import Path

    import numpy as np

    def read(key, expected):
        path = Path(root) / "cifar10.1" / f"cifar10.1_v6_{key}.npy"
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"CIFAR-10.1 v6 checksum mismatch for {path}")
        return np.load(BytesIO(raw), allow_pickle=False)

    images = read("data", "2997188e5816f5bd545dc77771b6227828c28146049fcecf3fa10775474cacc6")
    labels = read("labels", "ae40beda001693674edc94d925ee8268cfe68905f8f9aff800c8dcdfcd6c9448")
    return images, labels


def load_cifar102(root):
    """Load the official CIFAR-10.2 test split at revision 521467a52ad4."""
    from hashlib import sha256
    from io import BytesIO
    from pathlib import Path

    import numpy as np

    path = Path(root) / "cifar10.2" / "cifar102_test.npz"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != "e4fd6462bd5141ed293acd52ea570952f65d1bfd4ec9b068f87742f75a7a632e":
        raise ValueError(f"CIFAR-10.2 checksum mismatch for {path}")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        images, labels = data["images"], data["labels"]
    if (images.shape != (2000, 32, 32, 3) or images.dtype != np.uint8
            or labels.shape != (2000,) or not np.issubdtype(labels.dtype, np.integer)
            or labels.min() != 0 or labels.max() != 9):
        raise ValueError("Unexpected CIFAR-10.2 images or labels")
    return images, labels.astype(np.int64)


def load_datasets(root, *, include_test=True):
    training = _dataset(root, train=True)
    test = load_test(root) if include_test else None
    return split_dataset(training, test, validation_size=5000)
