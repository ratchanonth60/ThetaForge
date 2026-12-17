"""Rescore published MYOPIA outputs on their exact images. This is an in-sample comparison."""

import argparse
import hashlib
from io import BytesIO
from itertools import groupby
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch

from benchmarks import cifar10
from experiments.compare_vision import paired_gap, smallcnn_predictions, summarize
from experiments.vision import CLASSES, SEED


REPO = "IslamMesabah/myopia-benchmark"
REVISION = "bcb32e01054615a0d9b98e755e187b95ed0aa310"
FILES = {
    "data/cifar10/test.parquet": "b9509fe1e14c7fb94ff829e4636efbddf8c05c4a2c316f0cca66548cb2ddfdcd",
    "predictions/cifar10.parquet": "7bc770f6c649831bfd248c99b52ad773a1301ca5d64516c7616ff82a9d98764f",
}


def _load_archive():
    import duckdb
    from huggingface_hub import snapshot_download

    folder = Path(snapshot_download(REPO, repo_type="dataset", revision=REVISION,
                                    allow_patterns=list(FILES), token=False))
    for name, expected in FILES.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"MYOPIA file checksum mismatch for {name}")
    with duckdb.connect() as db:
        db.read_parquet(str(folder / "data/cifar10/test.parquet")).create_view("images")
        db.read_parquet(str(folder / "predictions/cifar10.parquet")).create_view("predictions")
        images = db.sql("SELECT image_id, image.bytes, label FROM images ORDER BY image_id").fetchall()
        records = db.sql("""
            SELECT model, temperature, image_id, label, zero_shot_prediction
            FROM predictions
            WHERE run_id = 0 AND NOT include_memory AND include_description = 0
              AND NOT include_zero_shot_label
            ORDER BY model, temperature, image_id
        """).fetchall()
    return images, records


def _align(images, dataset):
    """Verify source batch ids, pixels and labels before scoring any predictions."""
    indices = []
    for uid, encoded, label in images:
        match = re.fullmatch(r"batch_([1-5])_image_([0-9]{1,4})", uid)
        if not match:
            raise ValueError(f"Unexpected CIFAR-10 id {uid}")
        batch, offset = map(int, match.groups())
        index = (batch - 1) * 10000 + offset
        with Image.open(BytesIO(encoded)) as image:
            if (dataset.targets[index] != label
                    or not np.array_equal(image.convert("RGB"), dataset.data[index])):
                raise ValueError(f"Image or label mismatch for {uid}")
        indices.append(index)
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate CIFAR-10 images in MYOPIA")
    return indices


def compare(surgery_dir, data_dir):
    images, records = _load_archive()
    train, validation, _ = cifar10.load_datasets(data_dir, include_test=False)
    dataset = train.dataset
    indices = _align(images, dataset)
    labels = np.asarray(dataset.targets)[indices]
    if tuple(dataset.classes) != CLASSES or np.bincount(labels).tolist() != [100] * 10:
        raise ValueError("Expected 100 MYOPIA images per CIFAR-10 class")
    inputs = torch.stack([dataset.transform(dataset.data[i]) for i in indices])
    seeds, small = smallcnn_predictions(surgery_dir, inputs)
    baseline = (small["adamw_edited"] == labels).mean(0)
    expected = [(uid, label) for uid, _, label in images]
    results = {}
    for (model, temperature), rows in groupby(records, key=lambda row: row[:2]):
        rows = list(rows)
        if [(uid, label) for _, _, uid, label, _ in rows] != expected:
            raise ValueError(f"Incomplete or misaligned predictions for {model}, T={temperature}")
        pred = np.array([row[-1] for row in rows])
        correct = pred == labels
        results.setdefault(model, {})[str(temperature)] = {
            "accuracy": float(correct.mean()), "correct": int(correct.sum()),
            "invalid_counted_wrong": int(((pred < 0) | (pred >= 10)).sum()),
            "minus_edited_adamw": paired_gap(correct, baseline),
        }
    return {
        "scope": "In-sample only. Every image belongs to the original CIFAR-10 training batches.",
        "dataset": REPO, "revision": REVISION, "sha256": FILES,
        "condition": "zero-shot, run_id 0, no memory or descriptions, no tree label",
        "train_overlap": len(set(indices).intersection(train.indices)),
        "validation_overlap": len(set(indices).intersection(validation.indices)),
        "images": len(images), "seeds": seeds, "bootstrap_seed": SEED,
        "smallcnn": summarize(small, labels), "archived_predictions": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surgery_dir", type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    print(json.dumps(compare(args.surgery_dir, args.data_dir), indent=2, allow_nan=False))
