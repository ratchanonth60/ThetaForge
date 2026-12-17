"""Pair frozen vision predictions with the earlier SmallCNN surgery checkpoints."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from benchmarks import cifar10
from experiments.surgery import _load_checkpoint
from experiments.vision import CLASSES, SEED


def paired_gap(left, right):
    """Compare per-image correctness, keeping model seeds together in each draw."""
    if left.ndim != 1 or right.shape != left.shape or not len(left):
        raise ValueError("Expected aligned per-image correctness vectors")
    delta = left.astype(np.float64) - right
    rng = np.random.default_rng(SEED)
    means = []
    for _ in range(50):
        indices = rng.integers(len(delta), size=(100, len(delta)))
        means.extend(delta[indices].mean(1))
    return {
        "delta_pp": float(100 * delta.mean()),
        "interval_pp": (100 * np.quantile(means, [0.025, 0.975])).tolist(),
    }


@torch.inference_mode()
def smallcnn_predictions(surgery_dir, images):
    """Reload both sides of every saved pair in the two preselected families."""
    report = json.loads((surgery_dir / "report.json").read_text())
    # The initial readout reports predate the explicit mode field.
    if (report["pilot"] or report["benchmark"] != "cifar10" or "gains" not in report
            or report.get("mode", "readout") != "readout"):
        raise ValueError("Expected a completed readout surgery report")
    predictions = defaultdict(dict)
    for row in report["models"]:
        source = Path(row["source"])
        if source.stem not in ("adamw", "reconstructed"):
            continue
        seed = json.loads((source.parent / "report.json").read_text())["config"]["seed"]
        for mode, path, expected in (
            ("original", source, row["source_sha256"]),
            ("edited", surgery_dir / row["checkpoint"], row["sha256"]),
        ):
            model, digest = _load_checkpoint(path)
            group = predictions[f"{source.stem}_{mode}"]
            if digest != expected or seed in group:
                raise ValueError(f"Invalid or duplicate SmallCNN checkpoint {path}")
            group[seed] = torch.cat([model(x).argmax(1) for x in images.split(128)]).numpy()
    seeds = sorted(predictions["adamw_edited"])
    if len(predictions) != 4 or not seeds or any(sorted(p) != seeds for p in predictions.values()):
        raise ValueError("Expected the same seeds for both SmallCNN families")
    return seeds, {key: np.stack([group[s] for s in seeds]) for key, group in predictions.items()}


def reference_predictions(folder, split, images, labels):
    report = json.loads((folder / "report.json").read_text())
    saved = load_file(folder / f"{split}.safetensors")
    if (tuple(report["classes"]) != CLASSES or report[split]["size"] != len(labels)
            or not np.array_equal(labels, saved["labels"].numpy())
            or hashlib.sha256(images.tobytes()).hexdigest() != report[split]["images_sha256"]):
        raise ValueError(f"{folder} was evaluated on different {split} inputs")
    predictions = {}
    heads = {k: load_file(folder / f"{k}.safetensors") for k in ("original", "edited")}
    for mode, head in heads.items():
        logits = F.linear(saved["features"], **head)
        if logits.shape != (len(labels), len(CLASSES)) or not torch.isfinite(logits).all():
            raise ValueError(f"Invalid {split} logits for {folder} {mode}")
        pred = logits.argmax(1).numpy()
        loss = F.cross_entropy(logits, saved["labels"]).item()
        expected = report[split][mode]
        if ((pred == labels).mean() != expected["accuracy"]
                or not math.isclose(loss, expected["loss"], abs_tol=1e-6, rel_tol=1e-6)):
            raise ValueError(f"Could not reproduce {folder} {split} {mode}")
        predictions[mode] = pred
    # Recreate the intermediate state used by the SmallCNN surgery report.
    bias_logits = F.linear(saved["features"], heads["original"]["weight"], heads["edited"]["bias"])
    predictions["after_bias"] = bias_logits.argmax(1).numpy()
    return report["checkpoint"], predictions


def summarize(predictions, labels):
    """Average correctness over seeds. Do not vote or average logits."""
    scores = {}
    for name, values in predictions.items():
        if values.ndim not in (1, 2) or values.shape[-1] != len(labels):
            raise ValueError(f"Misaligned {name} predictions")
        correct = (np.atleast_2d(values) == labels).mean(0)
        scores[name] = {
            "accuracy": float(correct.mean()),
            "recall": {c: float(correct[labels == i].mean()) for i, c in enumerate(CLASSES)},
        }
    return scores


def compare(surgery_dir, references, data_dir):
    test = cifar10.load_test(data_dir)
    if tuple(test.classes) != CLASSES:
        raise ValueError("Unexpected CIFAR-10 label order")
    result = {"bootstrap": {"seed": SEED, "images_per_draw": "split size", "repeats": 5000}}
    for split, rgb, targets in (
        ("cifar10", test.data, test.targets), ("cifar101", *cifar10.load_cifar101(data_dir)),
    ):
        labels = np.asarray(targets)
        images = torch.stack([test.transform(x) for x in rgb])
        seeds, small = smallcnn_predictions(surgery_dir, images)
        baseline = {name: (values == labels).mean(0) for name, values in small.items()}
        models = {}
        for folder in references:
            name, predictions = reference_predictions(folder, split, rgb, labels)
            if name in models:
                raise ValueError(f"Duplicate reference {name}")
            before = predictions["original"] == labels
            bias = predictions["after_bias"] == labels
            after = predictions["edited"] == labels
            models[name] = {
                "scores": summarize(predictions, labels),
                "frozen_minus_edited_smallcnn": {
                    key: paired_gap(before, correct)
                    for key, correct in baseline.items() if key.endswith("_edited")
                },
                "edited_minus_frozen": paired_gap(after, before),
                "bias_minus_frozen": paired_gap(bias, before),
                "edited_minus_bias": paired_gap(after, bias),
                "fixed": int((after & ~before).sum()), "broken": int((before & ~after).sum()),
                "changed_predictions": int((predictions["original"] != predictions["edited"]).sum()),
            }
        result[split] = {
            "images": len(labels), "seeds": seeds, "smallcnn": summarize(small, labels),
            "references": models,
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surgery_dir", type=Path)
    parser.add_argument("references", type=Path, nargs="+")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    print(json.dumps(compare(args.surgery_dir, args.references, args.data_dir),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
