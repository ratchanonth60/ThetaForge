"""Frozen astronomy encoder versus web encoders on GZ Euclid (protocol: docs/DOMAIN-ENCODER.md)."""

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from experiments import frozen_gap as fg

DATASET = ("mwalmsley/gz_euclid", "c686441f638fa9d646c6b57b272652f7d047ed66")
CLASSES = ("problem", "merger", "round", "in-between", "cigar", "edge-on", "spiral")
PER_CLASS, THRESHOLD, MIN_VOTES = 2000, 0.6, 3
TIMM = {
    "convnext": (
        "timm/convnext_nano.in12k",
        "15fd00e9b9a7be75b5cf75286814ddc0e03a45d0",
    ),
    "zoobot": (
        "mwalmsley/zoobot-encoder-convnext_nano",
        "494bae25811233bb6cec2389322b09866bfdbe08",
    ),
}
ENCODERS = ("siglip", "convnext", "zoobot")
IMAGENET = (torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225]))
BOOTSTRAP_SEED = 20261218
DATA, RUNS = Path("data/domain-encoder"), Path("runs/domain-encoder")


# Labels and data --------------------------------------------------------------


def class_labels(votes):
    """Map vote-count columns to class indices, -1 when no rule or more than one rule matches."""

    def fraction(question, answer):
        total = votes[f"{question}-euclid_total-votes"]
        return np.where(
            total >= MIN_VOTES,
            votes[f"{question}-euclid_{answer}"] / np.maximum(total, 1),
            0.0,
        )

    smooth, featured = (
        fraction("smooth-or-featured", "smooth"),
        fraction("smooth-or-featured", "featured-or-disk"),
    )
    rules = [
        fraction("smooth-or-featured", "problem") >= THRESHOLD,
        fraction("merging", "merger") + fraction("merging", "major-disturbance")
        >= THRESHOLD,
        (smooth >= THRESHOLD) & (fraction("how-rounded", "round") >= THRESHOLD),
        (smooth >= THRESHOLD) & (fraction("how-rounded", "in-between") >= THRESHOLD),
        (smooth >= THRESHOLD) & (fraction("how-rounded", "cigar-shaped") >= THRESHOLD),
        (featured >= THRESHOLD) & (fraction("disk-edge-on", "yes") >= THRESHOLD),
        (featured >= THRESHOLD)
        & (fraction("disk-edge-on", "no") >= THRESHOLD)
        & (fraction("has-spiral-arms", "yes") >= THRESHOLD),
    ]
    matched = np.stack(rules)
    return np.where(matched.sum(0) == 1, matched.argmax(0), -1), int(
        (matched.sum(0) > 1).sum()
    )


def _read(split):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo, revision = DATASET
    path = hf_hub_download(
        repo,
        f"data/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision=revision,
    )
    table = pq.read_table(path)
    votes = {
        name: np.nan_to_num(
            table.column(name).to_numpy(zero_copy_only=False).astype(float)
        )
        for name in table.column_names
        if "-euclid_" in name
    }
    labels, multiple = class_labels(votes)
    images = [row["bytes"] for row in table.column("image").to_pylist()]
    return images, labels, multiple


def _decode(blobs):
    from PIL import Image

    out = []
    for blob in blobs:
        x = (
            torch.from_numpy(np.asarray(Image.open(io.BytesIO(blob)).convert("RGB")))
            .permute(2, 0, 1)[None]
            .float()
        )
        x = F.interpolate(
            x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False
        )
        out.append(x.round().clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0))
    return torch.stack(out)


def prepare():
    train, train_labels, train_multiple = _read("train")
    test, test_labels, test_multiple = _read("test")
    hashes = [hashlib.sha256(blob).hexdigest() for blob in train]
    keep = []
    for c in range(len(CLASSES)):
        members = sorted((h, i) for i, h in enumerate(hashes) if train_labels[i] == c)
        keep += [i for _, i in members[:PER_CLASS]]
    # Independent salted hash: the selection above already used the low end of the plain hash range.
    validation = [
        i
        for i in keep
        if int(hashlib.sha256(b"validation|" + train[i]).hexdigest()[:16], 16) / 2**64
        >= 1 - fg.VALIDATION_FRACTION
    ]
    support = sorted(set(keep) - set(validation))
    test_ids = [i for i, label in enumerate(test_labels) if label >= 0]
    if not validation or len(validation) == len(keep):
        raise ValueError("Validation split is empty or covers everything")
    splits = {
        "support": (support, train, train_labels),
        "validation": (sorted(validation), train, train_labels),
        "test": (test_ids, test, test_labels),
    }
    tensors, report = (
        {},
        {
            "source": DATASET[0],
            "revision": DATASET[1],
            "classes": CLASSES,
            "multiple_rules_dropped": {"train": train_multiple, "test": test_multiple},
        },
    )
    for split, (ids, blobs, labels) in splits.items():
        tensors[f"{split}_images"] = _decode([blobs[i] for i in ids])
        tensors[f"{split}_labels"] = torch.tensor(labels[ids], dtype=torch.int64)
        report[f"{split}_class_counts"] = np.bincount(
            labels[ids], minlength=len(CLASSES)
        ).tolist()
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / "gz_euclid.safetensors"
    save_file(tensors, path)
    report["sha256"] = fg._file_sha(path)
    fg._write_json(DATA / "gz_euclid.json", report)
    print({k: v for k, v in report.items() if k.endswith("counts")})


def load_data():
    path = DATA / "gz_euclid.safetensors"
    if (
        fg._file_sha(path)
        != json.loads((DATA / "gz_euclid.json").read_text())["sha256"]
    ):
        raise ValueError("Prepared data does not match its recorded hash")
    return load_file(path)


# Encoders ------------------------------------------------------------------------


def load_timm(name, device):
    import timm
    from huggingface_hub import hf_hub_download

    repo, revision = TIMM[name]
    weights = torch.load(
        hf_hub_download(repo, "pytorch_model.bin", revision=revision),
        map_location="cpu",
        weights_only=True,
    )
    model = timm.create_model("convnext_nano", pretrained=False, num_classes=0)
    model.load_state_dict(
        {k: v for k, v in weights.items() if not k.startswith("head.fc.")}, strict=True
    )
    return model.to(device).eval().requires_grad_(False)


def normalize(images, device, scheme):
    x = (
        F.interpolate(
            images.to(device).permute(0, 3, 1, 2).float(),
            size=(224, 224),
            mode="bilinear",
            antialias=True,
            align_corners=False,
        )
        / 255
    )
    if scheme == "imagenet":
        mean, std = (t.to(device)[:, None, None] for t in IMAGENET)
        return (x - mean) / std
    return x


@torch.inference_mode()
def _timm_features(model, images, device, scheme, batch_size=128):
    return torch.cat(
        [
            model(normalize(images[pos : pos + batch_size], device, scheme))
            .float()
            .cpu()
            for pos in range(0, len(images), batch_size)
        ]
    )


def features(device):
    data = load_data()
    RUNS.mkdir(parents=True, exist_ok=True)
    variants = {
        "siglip": None,
        "convnext": ("imagenet",),
        "zoobot": ("imagenet", "unit"),
    }
    for name, schemes in variants.items():
        model = fg.load_encoder(device) if name == "siglip" else load_timm(name, device)
        for scheme in schemes or (None,):
            out = {}
            for split in ("support", "validation", "test"):
                images = data[f"{split}_images"]
                out[f"{split}_features"] = (
                    fg.encode(model, images, device)
                    if name == "siglip"
                    else _timm_features(model, images, device, scheme)
                )
                out[f"{split}_labels"] = data[f"{split}_labels"]
            tag = f"{name}-{scheme}" if name == "zoobot" else name
            save_file(out, RUNS / f"features-{tag}.safetensors")
            print(
                tag,
                {k: tuple(v.shape) for k, v in out.items() if k.endswith("features")},
                flush=True,
            )


# Selection (validation only) ----------------------------------------------------


def _frozen_validation(cache):
    x, y, vx, vy = (
        cache[k]
        for k in (
            "support_features",
            "support_labels",
            "validation_features",
            "validation_labels",
        )
    )
    results = {}
    for k, seed in fg._settings():
        ids = fg.subset(y, k, seed)
        for arm, settings in fg.FROZEN.items():
            for setting in settings:
                results.setdefault(f"{arm}|{setting}|{k or 'all'}", {})[seed] = (
                    fg.accuracy(fg.frozen_scores(arm, setting, x[ids], y[ids], vx), vy)
                )
    chosen, best = {}, {}
    for k in (*fg.SHOTS, None):
        label = k or "all"
        means = {}
        for arm, settings in fg.FROZEN.items():
            setting = max(
                settings,
                key=lambda s: np.mean(list(results[f"{arm}|{s}|{label}"].values())),
            )
            chosen[f"{arm}|{label}"] = setting
            means[arm] = float(
                np.mean(list(results[f"{arm}|{setting}|{label}"].values()))
            )
        best[str(label)] = {"arm": max(means, key=means.get), "validation": means}
    return {"frozen": results, "chosen": chosen, "best_frozen": best}


def select(device, lora=True):
    selection = {}
    zoobot = {}
    for scheme in ("imagenet", "unit"):
        cache = load_file(RUNS / f"features-zoobot-{scheme}.safetensors")
        y = cache["support_labels"]
        ids = fg.subset(y, 16, 0)
        zoobot[scheme] = fg.accuracy(
            fg.frozen_scores(
                "prototype",
                None,
                cache["support_features"][ids],
                y[ids],
                cache["validation_features"],
            ),
            cache["validation_labels"],
        )
    scheme = max(zoobot, key=zoobot.get)
    selection["zoobot_normalization"] = {
        "validation_prototype_k16_seed0": zoobot,
        "chosen": scheme,
    }
    files = {
        "siglip": "features-siglip",
        "convnext": "features-convnext",
        "zoobot": f"features-zoobot-{scheme}",
    }
    for name, file in files.items():
        selection[name] = _frozen_validation(
            load_file(RUNS / f"{file}.safetensors")
        ) | {"features": file}
        print(
            name,
            {
                k: (v["arm"], round(max(v["validation"].values()), 4))
                for k, v in selection[name]["best_frozen"].items()
            },
            flush=True,
        )
    fg._write_json(RUNS / "selection.json", selection)
    if lora:
        selection["lora"] = _select_lora(selection["siglip"]["chosen"], device)
        fg._write_json(RUNS / "selection.json", selection)


def _select_lora(chosen, device):
    cache = load_file(RUNS / "features-siglip.safetensors")
    x, y, vy = (
        cache["support_features"],
        cache["support_labels"],
        cache["validation_labels"],
    )
    data = load_data()
    images, vimages = data["support_images"], data["validation_images"]
    (RUNS / "lora").mkdir(exist_ok=True)
    result = {}
    for k in (*fg.SHOTS, None):
        label = k or "all"
        runs = result.setdefault(str(label), {"grid": {}, "seeds": {}})

        def run(seed, rate):
            ids = fg.subset(y, k, seed)
            head = fg.fit_probe(x[ids], y[ids], chosen[f"probe|{label}"])
            trained, seconds = fg.train_lora(
                images[ids], y[ids], head, rate, seed, device
            )
            if trained is None:
                return {"rate": rate, "validation": None, "gpu_seconds": seconds}
            encoder, linear, state = trained
            path = RUNS / "lora" / f"k{label}-s{seed}-lr{rate:g}.safetensors"
            save_file(state, path)
            record = {
                "rate": rate,
                "validation": fg.accuracy(
                    fg.lora_scores(encoder, linear, vimages, device), vy
                ),
                "gpu_seconds": seconds,
                "adapter": path.name,
                "sha256": fg._file_sha(path),
            }
            print("lora", label, seed, record, flush=True)
            return record

        for rate in fg.RATES:
            runs["grid"][f"{rate:g}"] = run(0, rate)
        valid = [r for r in runs["grid"].values() if r["validation"] is not None]
        if not valid:
            raise RuntimeError(f"LoRA diverged at every rate for k={label}")
        best = max(valid, key=lambda r: r["validation"])
        runs["rate"], runs["seeds"]["0"] = best["rate"], best
        for seed in fg.SEEDS[1:] if k else ():
            runs["seeds"][str(seed)] = run(seed, best["rate"])
    return result


# Test, once after lock -------------------------------------------------------------


def bootstrap(difference):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = np.array(
        [
            difference[rng.integers(0, len(difference), len(difference))].mean()
            for _ in range(fg.DRAWS)
        ]
    )
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _frozen_correct(cache, chosen, arm, k):
    x, y, tx, ty = (
        cache[n]
        for n in ("support_features", "support_labels", "test_features", "test_labels")
    )
    seeds = list(fg.SEEDS) if k else [0]
    return torch.stack(
        [
            fg.frozen_scores(arm, chosen[f"{arm}|{k or 'all'}"], x[i], y[i], tx).argmax(
                1
            )
            == ty
            for i in (fg.subset(y, k, s) for s in seeds)
        ]
    ).double()


def _lora_correct(selection, k, device):
    timages = load_data()["test_images"]
    rows = []
    for seed in list(fg.SEEDS) if k else [0]:
        record = selection["lora"][str(k or "all")]["seeds"][str(seed)]
        state = load_file(RUNS / "lora" / record["adapter"])
        encoder = fg.load_encoder(device)
        fg.add_lora(encoder, seed)
        encoder.load_state_dict(state, strict=False)
        if set(fg.lora_state(encoder)) - set(state):
            raise ValueError("Adapter is missing LoRA tensors")
        linear = torch.nn.Linear(
            state["head.weight"].size(1), state["head.weight"].size(0)
        ).to(device)
        linear.load_state_dict(
            {"weight": state["head.weight"], "bias": state["head.bias"]}
        )
        rows.append(fg.lora_scores(encoder, linear, timages, device).argmax(1))
    return rows


def evaluate(device):
    lock, report_path = RUNS / "lock.sha256", RUNS / "report.json"
    if not lock.exists():
        raise SystemExit(f"Missing {lock}")
    if report_path.exists():
        raise SystemExit(f"{report_path} exists: test is opened once")
    subprocess.run(["sha256sum", "--check", "--quiet", str(lock)], check=True)
    selection = json.loads((RUNS / "selection.json").read_text())
    caches = {
        name: load_file(RUNS / f"{selection[name]['features']}.safetensors")
        for name in ENCODERS
    }
    ty = caches["siglip"]["test_labels"]
    for cache in caches.values():
        if not torch.equal(cache["test_labels"], ty):
            raise ValueError("Test labels differ between feature caches")
    report = {"accuracy": {}, "contrasts": {}, "per_class_recall": {}}
    for k in (*fg.SHOTS, None):
        label = str(k or "all")
        best = {}
        for name in ENCODERS:
            for arm in fg.FROZEN:
                correct = _frozen_correct(
                    caches[name], selection[name]["chosen"], arm, k
                )
                report["accuracy"][f"{name}|{arm}|{label}"] = correct.mean(1).tolist()
                if arm == selection[name]["best_frozen"][label]["arm"]:
                    best[name] = correct
        best["lora"] = torch.stack(
            [p == ty for p in _lora_correct(selection, k, device)]
        ).double()
        report["accuracy"][f"siglip|lora|{label}"] = best["lora"].mean(1).tolist()
        for name, correct in best.items():
            report["per_class_recall"][f"{name}|{label}"] = [
                correct[:, ty == c].mean().item() for c in range(len(CLASSES))
            ]
        for left, right in (
            ("zoobot", "siglip"),
            ("zoobot", "convnext"),
            ("zoobot", "lora"),
            ("lora", "siglip"),
        ):
            difference = (best[left] - best[right]).mean(0).numpy()
            report["contrasts"][f"{left}-{right}|{label}"] = {
                "difference": float(difference.mean()),
                "interval95": bootstrap(difference),
            }
    c = report["contrasts"]
    low, high = c["zoobot-siglip|16"]["interval95"]
    if low >= 0.03 and c["zoobot-convnext|16"]["interval95"][0] >= 0.03:
        decision = "domain pretraining lifts the ceiling"
    elif high < 0.01:
        decision = "no lift"
    else:
        decision = "inconclusive"
    report["decision"] = decision
    report["secondary_frozen_zoobot_reaches_lora"] = (
        c["zoobot-lora|16"]["interval95"][0] >= 0
    )
    fg._write_json(report_path, report)
    print(decision)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "features", "select", "evaluate")
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--skip-lora", action="store_true", help="Frozen arms only (development)"
    )
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if args.command == "prepare":
        prepare()
    elif args.command == "features":
        features(device)
    elif args.command == "select":
        select(device, lora=not args.skip_lora)
    else:
        evaluate(device)


if __name__ == "__main__":
    main()
