"""Edit existing CIFAR-10 SmallCNN checkpoints using only validation examples."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors import SafetensorError
from safetensors.torch import load, save_file
from torch.utils.data import DataLoader

from agents.evaluator import evaluate
from benchmarks import cifar10
from evolution.surgery import GAINS, SHIFTS, edit_readout, edit_threshold


def _load_checkpoint(path):
    raw = path.read_bytes()
    state = load(raw)
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in state.values()):
        raise ValueError(f"{path} must contain finite float32 SmallCNN weights")
    model = cifar10.build_model().eval().requires_grad_(False)
    model.load_state_dict(state, strict=True)
    return model, hashlib.sha256(raw).hexdigest()


def _features(extractor, dataset):
    rows = [(extractor(x), y) for x, y in DataLoader(dataset, batch_size=128)]
    return tuple(torch.cat(parts) for parts in zip(*rows))


def _select(source, output, validation, single_neuron):
    model, digest = _load_checkpoint(source)
    head = model.fc[-1]
    if single_neuron:
        layer = 4  # Last convolution, before ReLU and average pooling.
        edited, decisions = edit_threshold(
            model.fc[layer], head, *_features(model.fc[:layer + 1], validation)
        )
    else:
        layer = len(model.fc) - 1
        edited, decisions = edit_readout(head, *_features(model.fc[:-1], validation))

    original = model.fc[layer].state_dict()
    changes = {}
    for name, value in edited.state_dict().items():
        count = (value != original[name]).sum().item()
        if count:
            changes[f"fc.{layer}.{name}"] = count

    model.fc[layer] = edited
    save_file(model.state_dict(), output)
    return {
        "source": str(source), "source_sha256": digest,
        "checkpoint": output.name, "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "changed_parameters": changes, "validation": decisions,
        "channel_candidates": len(GAINS) * head.in_features,
    }


def _confirm(record, output_dir, test):
    model, digest = _load_checkpoint(Path(record["source"]))
    if digest != record["source_sha256"]:
        raise ValueError("Source changed after selection")
    selected, digest = _load_checkpoint(output_dir / record["checkpoint"])
    if digest != record["sha256"]:
        raise ValueError("Edited checkpoint changed after selection")
    loader = DataLoader(test, batch_size=128)
    scores = {
        "original": asdict(evaluate(model, loader)),
        "edited": asdict(evaluate(selected, loader)),
    }
    if "bias" in record["validation"]:
        model.fc[-1].bias.copy_(selected.fc[-1].bias)
        scores["after_bias"] = asdict(evaluate(model, loader))
    if not all(math.isfinite(row["loss"]) for row in scores.values()):
        raise ValueError("Non-finite test loss")
    return scores


@torch.inference_mode()
def run(checkpoints, output_dir, data_dir, *, pilot=False, single_neuron=False):
    """Freeze all edits before opening the test set. Always use a fresh directory."""
    if not checkpoints:
        raise ValueError("Provide at least one SmallCNN checkpoint")
    for source in checkpoints:
        if not source.is_file():
            raise FileNotFoundError(f"Missing input checkpoint: {source}")
    output_dir.mkdir(parents=True)
    validation = cifar10.load_datasets(data_dir, include_test=False)[1]
    records = []
    for i, source in enumerate(checkpoints, 1):
        output = output_dir / f"{i:02d}-{source.stem}.safetensors"
        records.append(_select(source, output, validation, single_neuron))
    report = {
        "benchmark": "cifar10", "pilot": pilot, "torch": torch.__version__,
        "validation_size": len(validation),
        "mode": "single_neuron" if single_neuron else "readout",
        "models": records,
    }
    if single_neuron:
        report["threshold_shifts_sd"] = list(SHIFTS)
    else:
        report["gains"] = list(GAINS)
    if not pilot:
        test = cifar10.load_test(data_dir)
        report["test_size"] = len(test)
        for record in records:
            record["test"] = _confirm(record, output_dir, test)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+", help="SmallCNN .safetensors files")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--pilot", action="store_true", help="Leave the test set unopened")
    parser.add_argument("--single-neuron", action="store_true",
                        help="Change at most one final convolution bias and freeze the readout")
    args = parser.parse_args(argv)
    try:
        report = run(args.checkpoints, args.output_dir, args.data_dir, pilot=args.pilot,
                     single_neuron=args.single_neuron)
    except (OSError, RuntimeError, ValueError, SafetensorError) as error:
        parser.error(str(error))
    for row in report["models"]:
        part = "validation" if args.pilot else "test"
        scores = row[part]
        before = scores["original"]["accuracy"]
        after = scores["selected" if args.pilot else "edited"]["accuracy"]
        count = sum(row["changed_parameters"].values())
        print(f"{row['source']} -> {row['checkpoint']} "
              f"({count} changed, {part} accuracy {before:.2%} -> {after:.2%})")
    print(args.output_dir / "report.json")


if __name__ == "__main__":
    main()
