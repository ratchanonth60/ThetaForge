"""Validate the hand-written galaxy classes, then score a disjoint Euclid holdout."""

import argparse
import csv
import io
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from experiments import galaxy_circuit as model

DATA = Path("data/gz_euclid/data/train-00000-of-00001.parquet")
REVISION = "c686441f638fa9d646c6b57b272652f7d047ed66"
SHA256 = "32954740be180cd7dfb5ac620cd9203fef670ea3e5feb93353b42f8bc1e5b185"
ADDITIONS = ("barred-spiral", "star")
CLASSES = model.CLASSES + ADDITIONS
SEED, DRAWS = 20261223, 5000
PER_CLASS = 2000


def labels(votes):
    """Apply the locked seven-class vote rule and require separate votes for each refinement."""
    def yes(question, *answers):
        prefix = f"{question}-euclid_"
        total = votes[prefix + "total-votes"]
        count = sum(votes[prefix + answer] for answer in answers)
        return (total >= 3) & (5 * count >= 3 * total)

    smooth = yes("smooth-or-featured", "smooth")
    disk = yes("smooth-or-featured", "featured-or-disk")
    rules = np.stack([
        yes("smooth-or-featured", "problem"),
        yes("merging", "merger", "major-disturbance"),
        *(smooth & yes("how-rounded", answer) for answer in ("round", "in-between", "cigar-shaped")),
        disk & yes("disk-edge-on", "yes"),
        disk & yes("disk-edge-on", "no") & yes("has-spiral-arms", "yes"),
    ])
    original = np.where(rules.sum(0) == 1, rules.argmax(0), -1)
    extended = original.copy()
    for parent, name, positive, negative in (
        ("spiral", "barred-spiral", yes("bar", "strong", "weak"), yes("bar", "no")),
        ("problem", "star", yes("problem", "star"), yes("problem", "artifact", "zoom")),
    ):
        group = original == CLASSES.index(parent)
        extended[group & ~negative] = -1
        extended[group & positive] = CLASSES.index(name)
    return original, extended


def samples(holdout):
    import pyarrow.parquet as pq

    with DATA.open("rb") as file:
        digest = sha256()
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
        if digest.hexdigest() != SHA256:
            raise ValueError(f"Unexpected dataset digest for {DATA}")
        parquet = pq.ParquetFile(file)
        columns = [k for k in parquet.schema_arrow.names if "-euclid_" in k and not k.endswith("_fraction")]
        table = parquet.read(columns=["image", *columns])
    votes = {k: table[k].to_numpy() for k in columns}
    original, extended = labels(votes)
    blobs = table["image"].combine_chunks().field("bytes").to_pylist()
    ids = split_indices(original, blobs, holdout)
    return [(i, blobs[i], original[i], extended[i]) for i in ids]


def split_indices(original, blobs, holdout):
    hashes = [sha256(blob).digest() for blob in blobs]
    groups = [sorted(np.flatnonzero(original == c), key=hashes.__getitem__) for c in range(len(model.CLASSES))]
    reserved = [i for group in groups for i in group[:PER_CLASS]]
    if not holdout:
        return sorted(i for i in reserved
                      if int.from_bytes(sha256(b"validation|" + blobs[i]).digest()[:8], "big") / 2**64 >= 0.85)

    # Exclude the entire earlier study, including support, and every duplicate JPEG.
    used = {hashes[i] for i in reserved}
    ids = []
    for group in groups:
        start = len(ids)
        for i in group[PER_CLASS:]:
            if hashes[i] not in used:
                ids.append(i)
                used.add(hashes[i])
            if len(ids) - start == PER_CLASS:
                break
        else:
            raise ValueError("Insufficient disjoint holdout images")
    return sorted(ids)


def score(original, extended, base, patched):
    def fraction(n, d):
        return float(n / d) if d else None

    valid = extended >= 0
    truth, before, after = extended[valid], base[valid], patched[valid]
    if not len(truth):
        raise ValueError("No confirmed labels")
    old = truth < len(model.CLASSES)
    correct, now = before == truth, after == truth
    fixes = int((~correct & now).sum())
    regressions = int((correct & ~now).sum())
    # Bootstrap the three possible paired outcomes (+1, -1, 0) without storing resampled images.
    n = len(truth)
    draws = np.random.default_rng(SEED).multinomial(n, [fixes / n, regressions / n, 1 - (fixes + regressions) / n],
                                                    size=DRAWS)
    interval = np.percentile((draws[:, 0] - draws[:, 1]) / n, [2.5, 97.5])
    additions = {}
    for name in ADDITIONS:
        wanted, called = truth == CLASSES.index(name), after == CLASSES.index(name)
        hits = int((wanted & called).sum())
        additions[name] = {
            "actual": int(wanted.sum()), "predicted": int(called.sum()), "correct": hits,
            "precision": fraction(hits, called.sum()), "recall": fraction(hits, wanted.sum()),
            "regressions": int((called & correct & ~now).sum()),
        }
    return {
        "n": len(original), "base_accuracy": float((original == base).mean()),
        "base_recall": {name: fraction(((original == c) & (base == c)).sum(), (original == c).sum())
                        for c, name in enumerate(model.CLASSES)},
        "extended": {
            "n": n, "excluded": int((~valid).sum()), "before": float(correct.mean()), "after": float(now.mean()),
            "fixes": fixes, "regressions": regressions, "delta": (fixes - regressions) / n,
            "interval95": interval.tolist(), "old_n": int(old.sum()),
            "old_before": fraction(correct[old].sum(), old.sum()), "old_after": fraction(now[old].sum(), old.sum()),
            "additions": additions,
        },
    }


def run(root, holdout=False):
    sources = [Path(__file__), Path(model.__file__)]
    paths = [Path("examples/galaxy") / f"{name}.json" for name in ADDITIONS]
    patches = model.load_patches(paths)
    if [(parent, c.names[0]) for parent, c in patches] != [("spiral", "barred-spiral"), ("problem", "star")]:
        raise ValueError("The Euclid vote labels require the documented parent and class names")
    config = {
        "source": "mwalmsley/gz_euclid", "revision": REVISION, "train_sha256": SHA256,
        "bootstrap_seed": SEED, "draws": DRAWS, "training_examples": 0, "passes_per_image": 1,
        "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sources + paths},
        "weight_sha256": {"base": model.BASE.fingerprint(),
                          **{c.names[0]: c.fingerprint() for _, c in patches}},
    }
    lock = root / "selection.json"
    report = root / "report.json" if holdout else lock
    csv_path = root / ("holdout.csv" if holdout else "validation.csv")
    if holdout:
        if report.exists() or csv_path.exists():
            raise FileExistsError("Holdout already opened")
        validation = json.loads(lock.read_text())
        if validation["config"] != config or validation["split"] != "validation":
            raise ValueError("Code or weights changed since validation")
        if sha256((root / "validation.csv").read_bytes()).hexdigest() != validation["csv_sha256"]:
            raise ValueError("Validation predictions changed since selection")
    elif root.exists():
        raise FileExistsError(f"Choose a fresh validation directory: {root}")

    rows = samples(holdout)
    if not holdout:
        root.mkdir(parents=True)
    results = []
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["row", "sha256", "original", "extended", "base", "prediction", *model.FEATURES])
        for index, blob, original, extended in rows:
            with Image.open(io.BytesIO(blob)) as image:
                values = model.measure(image)
            base = model.predict(values)
            prediction = model.predict(values, patches)
            results.append((original, extended, CLASSES.index(base), CLASSES.index(prediction)))
            writer.writerow([index, sha256(blob).hexdigest(), CLASSES[original],
                             CLASSES[extended] if extended >= 0 else "", base, prediction, *values.values()])
    metrics = score(*np.array(results).T)
    record = {"config": config, "split": csv_path.stem, "csv_sha256": sha256(csv_path.read_bytes()).hexdigest(),
              **metrics}
    with report.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--evaluate", action="store_true", help="Check the validation lock and score the holdout")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(args.output_dir, args.evaluate), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
