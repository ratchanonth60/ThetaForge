"""Compare training-set prototypes, fixed text prompts and sparse readout fitting."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from benchmarks import cifar10
from evolution.spatial import MAX_ITER, PENALTIES, fit_edit, rank_columns
from evolution.surgery import _improves, _scores
from experiments.spatial import _digest, select_edit, summarize_edits
from experiments.vision import CLASSES, MODELS, PROMPTS, SEED, _features, _load_reference, _write_json


GAINS = (1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1., 2., 4.)


def prompt_list():
    variants = ("a photo", "a blurry photo", "a low resolution photo", "a cropped photo",
                "a close-up photo", "a picture")
    texts = [p.replace("a photo", prefix) for prefix in variants for p in PROMPTS]
    return texts + [f"a photo of the {name}." for name in CLASSES]


@torch.inference_mode()
def _multi_prompt(head):
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, SiglipTextModel

    repo, revision = MODELS["siglip"]
    path = snapshot_download(repo, revision=revision, local_files_only=True,
                             allow_patterns=["*.json", "*.safetensors", "tokenizer.model"])
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    text = SiglipTextModel.from_pretrained(path, local_files_only=True, use_safetensors=True).eval()
    texts = prompt_list()
    vectors = []
    for i in range(0, len(texts), len(CLASSES)):
        inputs = processor(text=texts[i:i + len(CLASSES)], padding="max_length",
                           max_length=64, truncation=True, return_tensors="pt")
        vectors.append(F.normalize(text(**inputs).pooler_output))
    torch.testing.assert_close(vectors[0], F.normalize(head["weight"]), atol=1e-5, rtol=1e-5)
    weight = F.normalize(torch.stack(vectors).mean(0)) * head["weight"].norm(dim=1, keepdim=True)
    return {"weight": weight, "bias": head["bias"]}


@torch.no_grad()
def class_head(features, labels, classes, whiten):
    """Linear part of negative half squared distance, with optional shared covariance."""
    if (len(features) != len(labels) or len(labels) <= classes
            or not torch.equal(labels.unique(), torch.arange(classes))
            or not torch.isfinite(features).all()):
        raise ValueError("Expected finite training features covering every class")
    x = features.double()
    means = torch.stack([x[labels == i].mean(0) for i in range(classes)])
    center = means.mean(0)
    weight = means - center
    if whiten:
        residuals = x - means[labels]
        covariance = residuals.T @ residuals / (len(x) - classes)
        scale = covariance.diagonal().mean()
        if scale <= 0:
            raise ValueError("Cannot whiten features with no within-class variance")
        covariance.diagonal().add_(scale)
        weight = 2 * torch.linalg.solve(covariance, weight.T).T
    bias = -0.5 * ((means + center) * weight).sum(1)
    return {"weight": weight.to(features).contiguous(), "bias": bias.to(features)}


def merge(head, edit):
    """Fold the correction into a copy of the ten-class head for deployment."""
    result = {key: value.clone() for key, value in head.items()}
    if edit is not None:
        result["weight"][:, edit["columns"]] += edit["weight"]
        result["bias"] += edit["bias"]
    return result


def _scaled_edits(head, auxiliary, features):
    def rms(layer):
        logits = F.linear(features, **layer)
        return (logits - logits.mean(1, keepdim=True)).square().mean().sqrt()

    scale = rms(head) / rms(auxiliary)
    if not torch.isfinite(scale):
        raise ValueError("Degenerate auxiliary head")
    for gain in GAINS:
        yield gain, {"columns": torch.arange(features.size(1)),
                     "weight": auxiliary["weight"] * (gain * scale),
                     "bias": auxiliary["bias"] * (gain * scale)}


def _check_reference(name, report):
    if ((report["checkpoint"], report["revision"]) != MODELS[name]
            or tuple(report["classes"]) != CLASSES):
        raise ValueError("Unexpected reference revision or class order")


def _support_ids(train):
    ids = np.asarray(train.indices)
    labels = np.asarray(train.dataset.targets)
    selected = np.concatenate([ids[labels[ids] == c][:200] for c in range(len(CLASSES))])
    if tuple(train.dataset.classes) != CLASSES or len(set(selected)) != 2000:
        raise ValueError("Expected 200 distinct training examples per class")
    return selected


@torch.inference_mode()
def cache_support(name, device, source, folder, data_dir):
    folder.mkdir(parents=True)
    train = cifar10.load_datasets(data_dir, include_test=False)[0]
    ids = _support_ids(train)
    images = train.dataset.data[ids]
    batch = 32 if name == "vit" else 16
    encode, head, report = _load_reference(name, device)
    torch.testing.assert_close(head.state_dict(), load_file(source / "original.safetensors"))
    features, elapsed = _features(encode, images, batch, "support")
    path = folder / "train.safetensors"
    save_file({"features": features, "labels": torch.tensor(train.dataset.targets)[ids],
               "indices": torch.from_numpy(ids)}, path)
    report.update(split_seed=2026, per_class=200, batch_size=batch, encoding_seconds=elapsed,
                  images_sha256=hashlib.sha256(images.tobytes()).hexdigest(), cache_sha256=_digest(path))
    _write_json(folder / "support.json", report)


def _training_inputs(name, source, support, data_dir):
    train, validation, _ = cifar10.load_datasets(data_dir, include_test=False)
    ids = _support_ids(train)
    path = support / "train.safetensors"
    report = json.loads((support / "support.json").read_text())
    if ((report["checkpoint"], report["revision"]) != MODELS[name]
            or _digest(path) != report["cache_sha256"]
            or hashlib.sha256(train.dataset.data[ids].tobytes()).hexdigest() != report["images_sha256"]):
        raise ValueError("Support cache does not match the training data or checkpoint")
    sample = load_file(path)
    val = load_file(source / "validation.safetensors")
    labels = torch.tensor(train.dataset.targets)
    if (not torch.equal(sample["indices"], torch.from_numpy(ids))
            or not torch.equal(sample["labels"], labels[ids])
            or not torch.equal(val["labels"], labels[validation.indices])
            or set(ids).intersection(validation.indices)):
        raise ValueError("Mismatched or overlapping training and validation sets")
    return sample, val, report


def select_heads(name, source, support, output, data_dir):
    """Select on cached validation features and save independent linear heads."""
    output.mkdir(parents=True)
    report = json.loads((source / "selection.json").read_text())
    _check_reference(name, report)
    sample, val, origin = _training_inputs(name, source, support, data_dir)
    head = load_file(source / "original.safetensors")
    x, y = sample["features"], sample["labels"]
    vx, vy = val["features"], val["labels"]
    z, vz = (F.linear(inputs, **head) for inputs in (x, vx))
    split = len(vy) * 3 // 5
    baseline = _scores(vz, vy, split)
    if baseline["accuracy"] != report["validation"]["original"]["accuracy"]:
        raise ValueError("The original classifier failed its validation replay")
    log = {
        "support": origin, "validation_size": len(vy), "validation_split": split,
        "source_sha256": _digest(source / "original.safetensors"),
        "validation_sha256": _digest(source / "validation.safetensors"),
        "original": baseline, "max_iter": MAX_ITER, "heads": {},
    }

    def save(method, layer, info):
        path = output / f"{method}.safetensors"
        save_file(layer, path)
        actual = _scores(F.linear(vx, **load_file(path)), vy, split)
        changes = {k: int((v != head[k]).sum()) for k, v in layer.items()}
        if info.get("accepted") and not _improves(baseline, actual):
            raise ValueError("Merged readout failed the acceptance check")
        log["heads"][method] = dict(info, file=path.name, sha256=_digest(path),
                                    changed=changes, validation=actual)
        print(method, actual["accuracy"], changes, flush=True)

    save("original", head, {})
    save("previous", load_file(source / "edited.safetensors"), {})
    if name == "siglip":
        start = perf_counter()
        layer = _multi_prompt(head)
        save("prompts", layer, dict(prompts=prompt_list(), seconds=perf_counter() - start))
    start = perf_counter()
    columns = rank_columns(x, z, y, 32)
    candidates = ((p, fit_edit(x, z, y, columns, p)) for p in PENALTIES)
    edit, info = select_edit(candidates, vx, vz, vy)
    info.update(columns=columns.tolist(), seconds=perf_counter() - start)
    save("global_32", merge(head, edit), info)
    for method in ("temperature", "prototype", "whitened"):
        start = perf_counter()
        aux = head if method == "temperature" else class_head(x, y, len(CLASSES), method == "whitened")
        edit, info = select_edit(_scaled_edits(head, aux, x), vx, vz, vy)
        info["seconds"] = perf_counter() - start
        save(method, merge(head, edit), info)
    _write_json(output / "selection.json", log)
    return log


@torch.inference_mode()
def evaluate_heads(name, device, source, output, data_dir):
    selection = output / "selection.json"
    log = json.loads(selection.read_text())
    if (output / "report.json").exists():
        raise FileExistsError("This selection was already evaluated")
    old = json.loads((source / "report.json").read_text())
    _check_reference(name, old)
    if log["source_sha256"] != _digest(source / "original.safetensors"):
        raise ValueError("Source classifier changed after selection")
    heads = {}
    for method, info in log["heads"].items():
        path = output / info["file"]
        if _digest(path) != info["sha256"]:
            raise ValueError("Classifier changed after selection")
        heads[method] = load_file(path)
    report = {"selection_sha256": _digest(selection), "checkpoint": old["checkpoint"],
              "revision": old["revision"], "bootstrap": {"seed": SEED, "repeats": 5000}}
    test = cifar10.load_test(data_dir)
    if tuple(test.classes) != CLASSES:
        raise ValueError("Unexpected CIFAR-10 label order")
    for key, images, targets in (
        ("cifar10", test.data, test.targets),
        ("cifar101", *cifar10.load_cifar101(data_dir)),
        ("cifar102", *cifar10.load_cifar102(data_dir)),
    ):
        labels = torch.as_tensor(targets, dtype=torch.long)
        image_sha = hashlib.sha256(images.tobytes()).hexdigest()
        if key == "cifar102":
            encode, head, details = _load_reference(name, device)
            torch.testing.assert_close(head.state_dict(), heads["original"], atol=1e-5, rtol=1e-5)
            features, seconds = _features(encode, images, old["batch_size"], key)
            cache = output / "transfer_features.safetensors"
            save_file({"labels": labels, "features": features}, cache)
            report["transfer"] = dict(details, seconds=seconds, batch_size=old["batch_size"],
                                      cache_sha256=_digest(cache))
        else:
            data = load_file(source / f"{key}.safetensors")
            if image_sha != old[key]["images_sha256"] or not torch.equal(labels, data["labels"]):
                raise ValueError("Cached reference examples are misaligned")
            features = data["features"]
        predictions = {method: [F.linear(features, **params)] for method, params in heads.items()}
        result = summarize_edits(predictions, labels, output / f"{key}.safetensors")
        if key in old:
            for method, saved in (("original", "original"), ("previous", "edited")):
                if result["scores"][method]["accuracy"] != old[key][saved]["accuracy"]:
                    raise ValueError("Could not reproduce the previous held-out scores")
        result["images_sha256"] = image_sha
        report[key] = result
        print(key, {k: round(100 * v["accuracy"], 3) for k, v in result["scores"].items()},
              flush=True)
    _write_json(output / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--source", type=Path, required=True, help="Existing experiments.vision run")
    parser.add_argument("--support", type=Path, required=True, help="Create or reuse training features")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pilot", action="store_true", help="Save the selected heads without testing")
    modes.add_argument("--evaluate", action="store_true", help="Use a previously locked selection")
    args = parser.parse_args(argv)
    if not args.evaluate:
        if not args.support.exists():
            cache_support(args.model, args.device, args.source, args.support, args.data_dir)
        select_heads(args.model, args.source, args.support, args.output_dir, args.data_dir)
    if not args.pilot:
        evaluate_heads(args.model, args.device, args.source, args.output_dir, args.data_dir)


if __name__ == "__main__":
    main()
