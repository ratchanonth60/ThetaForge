"""Measure frozen vision references and validation-only readout edits on CIFAR."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from benchmarks import cifar10
from evolution.surgery import GAINS, edit_readout


MODELS = {
    "siglip": ("google/siglip2-giant-opt-patch16-256", "46d7129e1aa1527cc5a44d86fb35250df3abf0aa"),
    "vit": ("avanishd/vit-base-patch16-224-in21k-finetuned-cifar10",
            "7d3f7a2d28f5b3adf9ff711e51c5d849b43bc9a2"),
}
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
PROMPTS = [f"a photo of {'an' if name.startswith('a') else 'a'} {name}." for name in CLASSES]
SEED = 20261216


def _siglip_head(text_features, logit_scale, logit_bias):
    """Fold the fixed text side of SigLIP cosine similarity into a linear map."""
    head = nn.Linear(text_features.size(1), len(CLASSES)).eval().requires_grad_(False)
    head.weight.copy_(F.normalize(text_features) * logit_scale.exp())
    head.bias.copy_(logit_bias.expand(len(CLASSES)))
    return head


def _load_reference(name, device):
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoImageProcessor, AutoProcessor, SiglipModel, ViTForImageClassification

    repo, revision = MODELS[name]
    path = snapshot_download(repo, revision=revision, token=False,
                             allow_patterns=["*.json", "*.safetensors", "tokenizer.model"])
    model_type = SiglipModel if name == "siglip" else ViTForImageClassification
    model = model_type.from_pretrained(path, local_files_only=True, use_safetensors=True,
                                       dtype=torch.float32).eval().requires_grad_(False)
    details = {
        "checkpoint": repo, "revision": revision, "device": str(device),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    if name == "siglip":
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        tokens = processor(text=PROMPTS, padding="max_length", max_length=64, truncation=True,
                           return_tensors="pt")
        text = model.get_text_features(**tokens).pooler_output
        head = _siglip_head(text, model.logit_scale, model.logit_bias)
        images, encoder = processor.image_processor, model.vision_model
        details["prompts"] = PROMPTS
    else:
        labels = tuple(model.config.id2label[i] for i in range(model.num_labels))
        if labels != CLASSES:
            raise ValueError("Unexpected CIFAR-10 classifier label order")
        head = model.classifier
        images = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        encoder = model.vit
    details["encoder_parameters"] = sum(p.numel() for p in encoder.parameters())
    details["image_size"] = [images.size.height, images.size.width]
    encoder.to(device)

    def encode(rgb):
        pixels = images(images=list(rgb), return_tensors="pt").pixel_values
        output = encoder(pixel_values=pixels.to(device))
        if name == "siglip":
            return F.normalize(output.pooler_output.cpu())
        return output.last_hidden_state[:, 0].cpu()

    return encode, head, details


def _features(encode, images, batch_size, split):
    start = perf_counter()
    batches = []
    for pos in range(0, len(images), batch_size):
        batch = images[pos:pos + batch_size]
        values = encode(batch)
        if len(values) != len(batch) or not torch.isfinite(values).all():
            raise ValueError(f"Invalid {split} features at image {pos}")
        batches.append(values)
        count = pos + len(batch)
        if count == len(images) or count // 512 > pos // 512:
            print(f"{split} {count}/{len(images)} in {perf_counter() - start:.1f}s", flush=True)
    return torch.cat(batches), perf_counter() - start


def _score(logits, labels):
    loss = F.cross_entropy(logits, labels)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite test loss")
    correct = logits.argmax(1).eq(labels)
    return {"accuracy": correct.sum().item() / len(labels), "loss": loss.item()}, correct


def _tests(data_dir):
    test = cifar10.load_test(data_dir)
    if tuple(test.classes) != CLASSES:
        raise ValueError("Unexpected CIFAR-10 test label order")
    yield "cifar10", test.data, test.targets
    yield "cifar101", *cifar10.load_cifar101(data_dir)


def _write_json(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@torch.inference_mode()
def run(name, output_dir, data_dir, *, device="cpu", batch_size=16):
    """Keep both the frozen and selected heads, then score them on identical images."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    output_dir.mkdir(parents=True)
    encode, head, report = _load_reference(name, device)
    rng = torch.Generator().manual_seed(SEED)
    channels = torch.randperm(head.in_features, generator=rng)[:32].tolist()
    validation = cifar10.load_datasets(data_dir, include_test=False)[1]
    if tuple(validation.dataset.classes) != CLASSES:
        raise ValueError("Unexpected CIFAR-10 validation label order")
    images = validation.dataset.data[validation.indices]
    labels = torch.as_tensor(validation.dataset.targets, dtype=torch.long)[validation.indices]
    features, seconds = _features(encode, images, batch_size, "validation")
    edited, decision = edit_readout(head, features, labels, channels=channels)
    save_file({"features": features, "labels": labels}, output_dir / "validation.safetensors")
    del validation, images, features
    changes = {}
    for mode, layer in (("original", head), ("edited", edited)):
        save_file(layer.state_dict(), output_dir / f"{mode}.safetensors")
    for key, tensor in edited.state_dict().items():
        changes[key] = int((tensor != head.state_dict()[key]).sum())
    report.update(classes=CLASSES, batch_size=batch_size, channel_seed=SEED, channels=channels,
                  channel_candidates=len(channels) * len(GAINS), gains=GAINS,
                  changed_parameters=changes, validation=decision, validation_seconds=seconds)
    _write_json(output_dir / "selection.json", report)
    print(f"Locked readout with {sum(changes.values())} changed parameters", flush=True)

    for split, images, targets in _tests(data_dir):
        labels = torch.as_tensor(targets, dtype=torch.long)
        features, seconds = _features(encode, images, batch_size, split)
        original, before = _score(head(features), labels)
        selected, after = _score(edited(features), labels)
        save_file({"features": features, "labels": labels}, output_dir / f"{split}.safetensors")
        report[split] = {
            "size": len(images), "images_sha256": hashlib.sha256(images.tobytes()).hexdigest(),
            "encoding_seconds": seconds, "original": original, "edited": selected,
            "fixed": int((after & ~before).sum()), "broken": int((before & ~after).sum()),
        }
        print(f"{split} {original['accuracy']:.3%} -> {selected['accuracy']:.3%}", flush=True)
    _write_json(output_dir / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--data-dir", default=Path("data"), type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    run(args.model, args.output_dir, args.data_dir, device=args.device, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
