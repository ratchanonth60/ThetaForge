"""Compare changes to the original readout with equally small spatial additions."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from benchmarks import cifar10
from evolution.spatial import (
    MAX_ITER, PENALTIES, apply_edit, fit_edit, preserve_confident, rank_columns, spatial_inputs,
)
from evolution.surgery import _improves, _scores
from experiments.compare_vision import paired_gap
from experiments.surgery import _load_checkpoint
from experiments.vision import CLASSES, SEED, _write_json


CENTER_GAINS = (-0.125, -0.0625, -0.03125, 0.03125, 0.0625, 0.125, 0.25, 0.5)


def select_edit(candidates, features, logits, labels, center=None):
    """Rank on the first 60% of validation. Check only the winner and never retry."""
    split = len(labels) * 3 // 5
    if not split or len(logits) != len(features) or len(logits) != len(labels):
        raise ValueError("Expected aligned validation measurements")
    source = _scores(logits, labels, split)
    trials = []
    lowest = float("inf")
    for setting, edit in candidates:
        prediction = apply_edit(logits[:split], features[:split], edit,
                                None if center is None else center[:split])
        loss = F.cross_entropy(prediction, labels[:split]).item()
        trials.append({"setting": setting, "selection_loss": loss})
        if loss < lowest:
            lowest, winner, best = loss, edit, setting
    if not trials or not np.isfinite(lowest):
        raise ValueError("No finite validation candidate")
    proposed = _scores(apply_edit(logits, features, winner, center), labels, split)
    accepted = _improves(source, proposed)
    return winner if accepted else None, {
        "setting": best, "trials": trials, "accepted": accepted, "proposal": proposed,
        "selected": proposed if accepted else source,
    }


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def _extract(model, dataset):
    batches = []
    trunk, head = model.fc[:6], model.fc[8]
    for images, labels in DataLoader(dataset, batch_size=128):
        logits, features, center = spatial_inputs(trunk(images), head)
        batches.append((features, logits, labels, center))
    return tuple(torch.cat(parts) for parts in zip(*batches))


def _select_one(source, output, train, validation):
    model, digest = _load_checkpoint(source)
    config = json.loads((source.parent / "report.json").read_text())["config"]
    start = perf_counter()
    x, z, y, _ = _extract(model, train)
    val = _extract(model, validation)
    record = {
        "seed": config["seed"], "source": str(source), "source_sha256": digest,
        "upstream": config.get("revision") or config["checkpoint"],
        "extraction_seconds": perf_counter() - start, "edits": {},
        "original": _scores(val[1], val[2], len(val[2]) * 3 // 5),
    }
    start = perf_counter()
    existing = rank_columns(x[:, :32], z, y, 32)
    spatial = 32 + rank_columns(x[:, 32:], z, y, 128)
    random = 32 + torch.randperm(768, generator=torch.Generator().manual_seed(SEED))[:32]
    record["ranking_seconds"] = perf_counter() - start

    def save(name, candidates, count):
        start = perf_counter()
        edit, info = select_edit(candidates, *val)
        info.update(fit_and_selection_seconds=perf_counter() - start, proposed_values=count)
        if edit is not None:
            path = output / f"{record['seed']}-{name}.safetensors"
            save_file(edit, path, metadata={"source_sha256": digest})
            info.update(file=path.name, sha256=_digest(path))
        record["edits"][name] = info

    save("center", ((g, {"gain": torch.tensor(g)}) for g in CENTER_GAINS), 1)
    groups = {"bias": existing[:0]}
    for size in (1, 8, 32):
        groups[f"global_{size}"] = existing[:size]
        groups[f"spatial_{size}"] = spatial[:size]
    groups.update(random_32=random, spatial_128=spatial, full_800=torch.arange(800))
    for name, columns in groups.items():
        penalties = PENALTIES if len(columns) else (PENALTIES[0],)
        candidates = ((p, fit_edit(x, z, y, columns, p)) for p in penalties)
        save(name, candidates, 10 * (len(columns) + 1))
    return record


def select_models(sources, output, data_dir):
    """Freeze all edits for one checkpoint family, without loading test images."""
    if not sources or len({s.stem for s in sources}) != 1:
        raise ValueError("Supply one checkpoint family per output directory")
    seeds = [json.loads((s.parent / "report.json").read_text())["config"]["seed"] for s in sources]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Duplicate seed in checkpoint family")
    output.mkdir(parents=True)
    train, val, _ = cifar10.load_datasets(data_dir, include_test=False)
    if tuple(train.dataset.classes) != CLASSES:
        raise ValueError("Unexpected CIFAR-10 label order")
    records = []
    for source in sources:
        row = _select_one(source, output, train, val)
        records.append(row)
        print(f"Locked {source} with {sum(e['accepted'] for e in row['edits'].values())} accepted edits",
              flush=True)
    selection = dict(train_size=len(train), validation_size=len(val), split_seed=2026,
                     random_seed=SEED, max_iter=MAX_ITER, torch=torch.__version__, models=records)
    _write_json(output / "selection.json", selection)
    return selection


def _load_source(record):
    model, digest = _load_checkpoint(Path(record["source"]))
    if digest != record["source_sha256"]:
        raise ValueError("Source checkpoint changed after selection")
    return model


def _load_edit(folder, info):
    if not info["accepted"]:
        return None
    path = folder / info["file"]
    if _digest(path) != info["sha256"]:
        raise ValueError("Readout edit changed after selection")
    return load_file(path)


def load_model_edit(folder, record, name):
    """Reload both halves of a locked pair, checking them against the selection log."""
    return _load_source(record), _load_edit(folder, record["edits"][name])


@torch.no_grad()
def predict(model, edit, images, *, protect=False):
    """Classify normalized CIFAR images with the optional sidecar correction."""
    if edit is None:
        return model(images)
    logits, features, center = spatial_inputs(model.fc[:6](images), model.fc[8])
    corrected = apply_edit(logits, features, edit, center)
    return preserve_confident(logits, corrected) if protect else corrected


def _compare(left, right, labels):
    a, b = left.eq(labels), right.eq(labels)
    return {
        **paired_gap(a.double().mean(0).numpy(), b.double().mean(0).numpy()),
        "fixed": int((a & ~b).sum()), "broken": int((b & ~a).sum()),
        "changed": int((left != right).sum()),
        "per_model_delta_pp": (100 * (a.double() - b.double()).mean(1)).tolist(),
    }


def summarize_edits(outputs, labels, path):
    """Score each model independently and keep its image-level predictions for replay."""
    predictions, summary = {}, {}
    for name, rows in outputs.items():
        logits = torch.stack(rows)
        if (logits.shape != (len(outputs["original"]), len(labels), len(CLASSES))
                or not torch.isfinite(logits).all()):
            raise ValueError(f"Invalid logits for {name}")
        predictions[name] = logits.argmax(2)
        scores = predictions[name].eq(labels).double().mean(1)
        summary[name] = {
            "accuracy": scores.mean().item(), "per_model_accuracy": scores.tolist(),
            "loss": float(F.cross_entropy(logits.flatten(0, 1), labels.repeat(len(rows)))),
        }
    for name, pred in predictions.items():
        if name != "original":
            summary[name]["vs_original"] = _compare(pred, predictions["original"], labels)
    save_file({**predictions, "labels": labels}, path)
    return {"images": len(labels), "scores": summary, "predictions_sha256": _digest(path)}


@torch.no_grad()
def evaluate(output, data_dir):
    selection = output / "selection.json"
    records = json.loads(selection.read_text())["models"]
    report = {
        "selection_sha256": _digest(selection), "seeds": [r["seed"] for r in records],
        "bootstrap": {"seed": SEED, "repeats": 5000, "unit": "image"},
    }
    if (output / "report.json").exists():
        raise FileExistsError("This selection was already evaluated")
    models = [(_load_source(r), {k: _load_edit(output, info) for k, info in r["edits"].items()})
              for r in records]
    test = cifar10.load_test(data_dir)
    if tuple(test.classes) != CLASSES:
        raise ValueError("Unexpected CIFAR-10 label order")
    for split, rgb, labels in (
        ("cifar10", test.data, test.targets),
        ("cifar101", *cifar10.load_cifar101(data_dir)),
        ("cifar102", *cifar10.load_cifar102(data_dir)),
    ):
        y = torch.as_tensor(labels, dtype=torch.long)
        dataset = TensorDataset(torch.stack([test.transform(image) for image in rgb]), y)
        outputs = {key: [] for key in ("original", *models[0][1], "protected_32")}
        for model, edits in models:
            features, logits, targets, center = _extract(model, dataset)
            if not torch.equal(targets, y):
                raise ValueError("Example order changed during feature extraction")
            outputs["original"].append(logits)
            for name, edit in edits.items():
                outputs[name].append(apply_edit(logits, features, edit, center))
            outputs["protected_32"].append(preserve_confident(logits, outputs["spatial_32"][-1]))
        result = summarize_edits(outputs, y, output / f"{split}.safetensors")
        result["images_sha256"] = hashlib.sha256(rgb.tobytes()).hexdigest()
        result["protected_count"] = int((torch.stack(outputs["original"]).softmax(2).amax(2) >= 0.90).sum())
        spatial = torch.stack(outputs["spatial_32"]).argmax(2)
        for control in ("global_32", "random_32"):
            other = torch.stack(outputs[control]).argmax(2)
            result[f"spatial_32_vs_{control}"] = _compare(spatial, other, y)
        report[split] = result
        print(split, {k: round(100 * v["accuracy"], 3) for k, v in result["scores"].items()},
              flush=True)
    _write_json(output / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="*", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pilot", action="store_true", help="Select only, with no test access")
    modes.add_argument("--evaluate", action="store_true", help="Score a saved selection once")
    args = parser.parse_args(argv)
    if args.evaluate and args.checkpoints:
        parser.error("--evaluate reads the sources from selection.json")
    if not args.evaluate:
        select_models(args.checkpoints, args.output_dir, args.data_dir)
    if not args.pilot:
        evaluate(args.output_dir, args.data_dir)


if __name__ == "__main__":
    main()
