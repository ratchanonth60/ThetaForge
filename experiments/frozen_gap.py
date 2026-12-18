"""Measure the gap between frozen-feature heads and LoRA (protocol: docs/FROZEN-GAP.md)."""

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from experiments.prototypes import class_head

ENCODER = ("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2")
GALAXY = ("matthieulel/galaxy10_decals", "d1cfafdcce69ca7cd25aecce1a0b578cf07e6a30")
DATASETS = ("galaxy10", "cifar10")
SHOTS = (5, 16, 64)
SEEDS = range(5)
SHRINKS = (0.1, 0.3, 1., 3.)
PENALTIES = (1e-4, 1e-3, 1e-2)
RATES = (1e-4, 3e-4, 1e-3)
STEPS, BATCH, RANK, ALPHA = 500, 32, 8, 16
VALIDATION_FRACTION = 0.15
BOOTSTRAP_SEED, DRAWS = 20261217, 5000
DATA, RUNS = Path("data/frozen-gap"), Path("runs/frozen-gap")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


# Data -----------------------------------------------------------------------

def in_validation(image):
    """Assign by SHA-256 of the RGB bytes: the top 15% of the hash range is validation."""
    return int(_sha(image.tobytes())[:16], 16) / 2 ** 64 >= 1 - VALIDATION_FRACTION


def _galaxy():
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image

    repo, revision = GALAXY
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
                   if f.endswith(".parquet"))

    def read(split):
        images, labels = [], []
        for name in (f for f in files if f.split("/")[-1].startswith(split)):
            table = pq.read_table(hf_hub_download(repo, name, repo_type="dataset", revision=revision))
            for row in table.to_pylist():
                images.append(np.asarray(Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")))
                labels.append(row["label"])
        return np.stack(images), np.asarray(labels)

    train, train_labels = read("train")
    test, test_labels = read("test")
    test_hashes = {_sha(image.tobytes()) for image in test}
    keep = np.array([_sha(image.tobytes()) not in test_hashes for image in train])
    validation = np.array([in_validation(image) for image in train])
    return {
        "support": (train[keep & ~validation], train_labels[keep & ~validation]),
        "validation": (train[keep & validation], train_labels[keep & validation]),
        "test": (test, test_labels),
    }, {"source": repo, "revision": revision, "train_matching_test_dropped": int((~keep).sum())}


def _cifar():
    from benchmarks import cifar10

    train, validation, test = cifar10.load_datasets("data")
    images, labels = train.dataset.data, np.asarray(train.dataset.targets)
    split = lambda subset: (images[subset.indices], labels[subset.indices])
    return {"support": split(train), "validation": split(validation),
            "test": (test.data, np.asarray(test.targets))}, {"source": "torchvision CIFAR10, split seed 2026"}


def prepare(name):
    splits, report = (_galaxy if name == "galaxy10" else _cifar)()
    DATA.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for split, (images, labels) in splits.items():
        tensors[f"{split}_images"] = torch.from_numpy(np.ascontiguousarray(images))
        tensors[f"{split}_labels"] = torch.from_numpy(labels.astype(np.int64))
        report[f"{split}_count"] = len(labels)
        report[f"{split}_class_counts"] = np.bincount(labels, minlength=10).tolist()
    path = DATA / f"{name}.safetensors"
    save_file(tensors, path)
    report["sha256"] = _file_sha(path)
    _write_json(DATA / f"{name}.json", report)
    print(name, {k: v for k, v in report.items() if k.endswith("count")})


def _load_data(name):
    data = load_file(DATA / f"{name}.safetensors")
    if _file_sha(DATA / f"{name}.safetensors") != json.loads((DATA / f"{name}.json").read_text())["sha256"]:
        raise ValueError(f"{name} data does not match its recorded hash")
    return data


# Encoder and LoRA ------------------------------------------------------------

def preprocess(images, device):
    x = images.to(device).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
    return (x / 255 - 0.5) / 0.5


def load_encoder(device):
    from transformers import SiglipVisionModel

    repo, revision = ENCODER
    return SiglipVisionModel.from_pretrained(repo, revision=revision).to(device).eval().requires_grad_(False)


class LoRALinear(nn.Module):
    def __init__(self, base, generator):
        super().__init__()
        self.base = base
        bound = 1 / base.in_features ** 0.5
        self.a = nn.Parameter(torch.empty(RANK, base.in_features).uniform_(-bound, bound, generator=generator)
                              .to(base.weight))
        self.b = nn.Parameter(torch.zeros(base.out_features, RANK).to(base.weight))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * (ALPHA / RANK)


def add_lora(encoder, seed):
    generator = torch.Generator().manual_seed(seed)
    attentions = [m for m in encoder.modules() if isinstance(getattr(m, "q_proj", None), nn.Linear)]
    if not attentions:
        raise ValueError("No attention layers with q_proj and v_proj found")
    for attention in attentions:
        attention.q_proj = LoRALinear(attention.q_proj, generator)
        attention.v_proj = LoRALinear(attention.v_proj, generator)
    return [p for m in encoder.modules() if isinstance(m, LoRALinear) for p in (m.a, m.b)]


def lora_state(encoder):
    return {name: p.detach().cpu().contiguous() for name, p in encoder.named_parameters()
            if name.endswith((".a", ".b"))}


@torch.inference_mode()
def encode(encoder, images, device, batch_size=64):
    out = []
    for pos in range(0, len(images), batch_size):
        out.append(encoder(pixel_values=preprocess(images[pos:pos + batch_size], device)).pooler_output.float().cpu())
    return torch.cat(out)


def features(name, device):
    data = _load_data(name)
    encoder = load_encoder(device)
    out, start = {}, perf_counter()
    for split in ("support", "validation", "test"):
        out[f"{split}_features"] = encode(encoder, data[f"{split}_images"], device)
        out[f"{split}_labels"] = data[f"{split}_labels"]
        print(name, split, tuple(out[f"{split}_features"].shape), f"{perf_counter() - start:.1f}s", flush=True)
    folder = RUNS / name
    folder.mkdir(parents=True, exist_ok=True)
    save_file(out, folder / "features.safetensors")


# Frozen heads (CPU, float64) ----------------------------------------------------

def subset(labels, k, seed):
    """k indices per class from the support pool, or all of them when k is None."""
    if k is None:
        return torch.arange(len(labels))
    generator = torch.Generator().manual_seed(seed)
    picks = []
    for c in range(int(labels.max()) + 1):
        pool = (labels == c).nonzero().flatten()
        if len(pool) < k:
            raise ValueError(f"Class {c} has {len(pool)} support examples, fewer than {k}")
        picks.append(pool[torch.randperm(len(pool), generator=generator)[:k]])
    return torch.cat(picks)


def prototype_scores(x, y, query):
    x, query = F.normalize(x.double()), F.normalize(query.double())
    means = F.normalize(torch.stack([x[y == c].mean(0) for c in range(int(y.max()) + 1)]))
    return query @ means.T


def lda_scores(x, y, query):
    return F.linear(query.double(), **{k: v.double() for k, v in class_head(x.double(), y, int(y.max()) + 1, True).items()})


def gaussian_scores(x, y, query, shrink):
    """Per-class mean and shrunk covariance on L2-normalized features, Gaussian log density."""
    x, query = F.normalize(x.double()), F.normalize(query.double())
    classes = int(y.max()) + 1
    means = torch.stack([x[y == c].mean(0) for c in range(classes)])
    scale = (x - means[y]).square().mean()
    scores = []
    for c in range(classes):
        residual = x[y == c] - means[c]
        covariance = residual.T @ residual / max(len(residual) - 1, 1)
        covariance.diagonal().add_(shrink * scale)
        chol = torch.linalg.cholesky(covariance)
        z = torch.linalg.solve_triangular(chol, (query - means[c]).T, upper=False)
        scores.append(-0.5 * z.square().sum(0) - chol.diagonal().log().sum())
    return torch.stack(scores, 1)


def fit_probe(x, y, penalty):
    """Multinomial logistic regression on standardized features, folded back to raw features."""
    x = x.double()
    mean, std = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)
    z = (x - mean) / std
    classes = int(y.max()) + 1
    weight = torch.zeros(classes, x.size(1), dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(classes, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(F.linear(z, weight, bias), y) + penalty * weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    weight = weight.detach() / std
    return {"weight": weight, "bias": bias.detach() - weight @ mean}


def frozen_scores(arm, setting, x, y, query):
    if arm == "prototype":
        return prototype_scores(x, y, query)
    if arm == "lda":
        return lda_scores(x, y, query)
    if arm == "gaussian":
        return gaussian_scores(x, y, query, setting)
    return F.linear(query.double(), **fit_probe(x, y, setting))


FROZEN = {"prototype": (None,), "lda": (None,), "gaussian": SHRINKS, "probe": PENALTIES}


def accuracy(scores, labels):
    return (scores.argmax(1) == labels).double().mean().item()


# LoRA (CUDA) ------------------------------------------------------------------

def train_lora(images, labels, head, rate, seed, device):
    torch.manual_seed(seed)
    encoder = load_encoder(device)
    parameters = add_lora(encoder, seed)
    linear = nn.Linear(head["weight"].size(1), head["weight"].size(0)).to(device)
    with torch.no_grad():
        linear.weight.copy_(head["weight"].float())
        linear.bias.copy_(head["bias"].float())
    optimizer = torch.optim.AdamW(parameters + list(linear.parameters()), lr=rate, weight_decay=0.)
    generator = torch.Generator().manual_seed(seed)
    encoder.train()
    start = perf_counter()
    for _ in range(STEPS):
        batch = torch.randint(len(labels), (BATCH,), generator=generator)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = linear(encoder(pixel_values=preprocess(images[batch], device)).pooler_output)
        loss = F.cross_entropy(logits.float(), labels[batch].to(device))
        if not torch.isfinite(loss):
            return None, perf_counter() - start
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    encoder.eval()
    state = lora_state(encoder) | {"head.weight": linear.weight.detach().cpu(), "head.bias": linear.bias.detach().cpu()}
    return (encoder, linear, state), perf_counter() - start


@torch.inference_mode()
def lora_scores(encoder, linear, images, device, batch_size=128):
    out = []
    for pos in range(0, len(images), batch_size):
        with torch.autocast(device.type, dtype=torch.bfloat16):
            out.append(linear(encoder(pixel_values=preprocess(images[pos:pos + batch_size], device)).pooler_output).float().cpu())
    return torch.cat(out)


def _settings():
    return [(k, seed) for k in SHOTS for seed in SEEDS] + [(None, 0)]


def select(name, device):
    folder = RUNS / name
    cache = load_file(folder / "features.safetensors")
    x, y = cache["support_features"], cache["support_labels"]
    vx, vy = cache["validation_features"], cache["validation_labels"]
    selection = {"frozen": {}, "lora": {}, "best_frozen": {}}
    # Frozen arms: every setting, every seed.
    for k, seed in _settings():
        ids = subset(y, k, seed)
        for arm, settings in FROZEN.items():
            for setting in settings:
                key = f"{arm}|{setting}|{k or 'all'}"
                selection["frozen"].setdefault(key, {})[seed] = accuracy(frozen_scores(arm, setting, x[ids], y[ids], vx), vy)
    chosen = {}
    for k in (*SHOTS, None):
        label = k or "all"
        means = {}
        for arm, settings in FROZEN.items():
            best = max(settings, key=lambda s: np.mean(list(selection["frozen"][f"{arm}|{s}|{label}"].values())))
            chosen[f"{arm}|{label}"] = best
            means[arm] = np.mean(list(selection["frozen"][f"{arm}|{best}|{label}"].values()))
        selection["best_frozen"][label] = {"arm": max(means, key=means.get), "validation": means}
    selection["chosen"] = chosen
    _write_json(folder / "selection.json", selection)
    # LoRA: choose the rate with seed 0, then run seeds 1-4.
    data = _load_data(name)
    images, vimages = data["support_images"], data["validation_images"]
    (folder / "lora").mkdir(exist_ok=True)
    for k in (*SHOTS, None):
        label = k or "all"
        runs = selection["lora"].setdefault(str(label), {"grid": {}, "seeds": {}})
        def run(seed, rate):
            ids = subset(y, k, seed)
            head = fit_probe(x[ids], y[ids], chosen[f"probe|{label}"])
            result, seconds = train_lora(images[ids], y[ids], head, rate, seed, device)
            if result is None:
                return {"rate": rate, "validation": None, "gpu_seconds": seconds}
            encoder, linear, state = result
            path = folder / "lora" / f"k{label}-s{seed}-lr{rate:g}.safetensors"
            save_file(state, path)
            record = {"rate": rate, "validation": accuracy(lora_scores(encoder, linear, vimages, device), vy),
                      "gpu_seconds": seconds, "adapter": path.name, "sha256": _file_sha(path)}
            print(name, label, seed, record, flush=True)
            return record
        for rate in RATES:
            runs["grid"][f"{rate:g}"] = run(0, rate)
        valid = [r for r in runs["grid"].values() if r["validation"] is not None]
        if not valid:
            raise RuntimeError(f"LoRA diverged at every rate for k={label}; see docs/FROZEN-GAP.md#development")
        best = max(valid, key=lambda r: r["validation"])
        runs["rate"] = best["rate"]
        runs["seeds"]["0"] = best
        for seed in (SEEDS[1:] if k else ()):
            runs["seeds"][str(seed)] = run(seed, best["rate"])
        _write_json(folder / "selection.json", selection)


# Test, once after lock -----------------------------------------------------------

def check_lock():
    lock = RUNS / "lock.sha256"
    if not lock.exists():
        raise SystemExit(f"Missing {lock}: lock the protocol before opening test")
    subprocess.run(["sha256sum", "--check", "--quiet", str(lock)], check=True)


def bootstrap(difference):
    """Paired percentile interval for the mean of per-image differences (seeds pre-averaged)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = np.array([difference[rng.integers(0, len(difference), len(difference))].mean() for _ in range(DRAWS)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(name, device):
    folder = RUNS / name
    report_path = folder / "report.json"
    if report_path.exists():
        raise SystemExit(f"{report_path} exists: test is opened once")
    selection = json.loads((folder / "selection.json").read_text())
    cache = load_file(folder / "features.safetensors")
    x, y = cache["support_features"], cache["support_labels"]
    tx, ty = cache["test_features"], cache["test_labels"]
    timages = _load_data(name)["test_images"]
    report = {"frozen": {}, "lora": {}, "gap": {}}
    for k in (*SHOTS, None):
        label = k or "all"
        seeds = list(SEEDS) if k else [0]
        correct = {}
        for arm in FROZEN:
            setting = selection["chosen"][f"{arm}|{label}"]
            rows = [(frozen_scores(arm, setting, x[i], y[i], tx).argmax(1) == ty)
                    for i in (subset(y, k, s) for s in seeds)]
            correct[arm] = torch.stack(rows).double()
            report["frozen"][f"{arm}|{label}"] = correct[arm].mean(1).tolist()
        rows = []
        for seed in seeds:
            record = selection["lora"][str(label)]["seeds"][str(seed)]
            state = load_file(folder / "lora" / record["adapter"])
            encoder = load_encoder(device)
            add_lora(encoder, seed)
            encoder.load_state_dict(state, strict=False)
            missing = set(lora_state(encoder)) - set(state)
            if missing:
                raise ValueError(f"Adapter is missing {sorted(missing)[:3]}")
            linear = nn.Linear(state["head.weight"].size(1), state["head.weight"].size(0)).to(device)
            linear.load_state_dict({"weight": state["head.weight"], "bias": state["head.bias"]})
            rows.append(lora_scores(encoder, linear, timages, device).argmax(1) == ty)
        lora = torch.stack(rows).double()
        report["lora"][str(label)] = lora.mean(1).tolist()
        best = selection["best_frozen"][str(label)]["arm"]
        difference = (lora - correct[best]).mean(0).numpy()
        report["gap"][str(label)] = {"best_frozen": best, "gap": float(difference.mean()),
                                     "interval95": bootstrap(difference),
                                     "per_class_recall_lora": [lora[:, ty == c].mean().item() for c in range(10)],
                                     "per_class_recall_frozen": [correct[best][:, ty == c].mean().item() for c in range(10)]}
    _write_json(report_path, report)
    return report


def decide():
    galaxy, cifar = (json.loads((RUNS / name / "report.json").read_text())["gap"]["16"] for name in DATASETS)
    low, high = galaxy["interval95"]
    if low >= 0.03 and galaxy["gap"] > cifar["gap"]:
        return "step 2 justified"
    if high < 0.01:
        return "stop: frozen head is enough"
    return "inconclusive"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "features", "select", "evaluate"))
    parser.add_argument("datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if args.command == "evaluate":
        check_lock()
        for name in args.datasets:
            evaluate(name, device)
        if all((RUNS / name / "report.json").exists() for name in DATASETS):
            decision = decide()
            _write_json(RUNS / "decision.json", {"decision": decision})
            print(decision)
        return
    for name in args.datasets:
        {"prepare": prepare, "features": lambda n: features(n, device),
         "select": lambda n: select(n, device)}[args.command](name)


if __name__ == "__main__":
    main()
