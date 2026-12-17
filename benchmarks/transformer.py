from .cifar10 import load_datasets


def build_model():
    from torchvision.models import VisionTransformer

    # Use the first two blocks and dimensions from Theta's ViT quickstart.
    return VisionTransformer(
        image_size=32, patch_size=4, num_layers=2, num_heads=6,
        hidden_dim=384, mlp_dim=1536, num_classes=10,
    )
