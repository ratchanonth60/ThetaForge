from . import split_dataset
from .cifar10 import build_model


def load_datasets(root, *, include_test=True):
    from torchvision import datasets, transforms

    # Preserve the CNN parameter names and shapes for the checkpoint's LAPE.
    transform = transforms.Compose([
        transforms.Pad(2), transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(), transforms.Normalize((0.1307,) * 3, (0.3081,) * 3),
    ])
    training = datasets.MNIST(root, train=True, download=True, transform=transform)
    test = datasets.MNIST(root, train=False, download=True, transform=transform) if include_test else None
    return split_dataset(training, test, validation_size=5000)
