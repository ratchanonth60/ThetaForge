"""Build a labelled Galaxy Zoo 2 ring split, score rules on validation, then open the holdout once."""

import argparse
import csv
import gzip
import io
import json
import os
import re
import zipfile
from collections import Counter
from hashlib import sha256
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.circuit_compiler import Extension, classify, load_rules

DATA = Path("data/gz2")
TABLES = ("buta2017_cvrhs.tsv", "gz2_hart16.csv.gz")
NEGATIVES = 4000
VIEWS = ("half", "full")


def ring_group(outer, inner):
    """Group a CVRHS outer and inner variety. The catalogue writes a pseudoring's prime as P."""
    outer, inner = outer.strip(), inner.strip()
    if re.fullmatch(r"\((R|R1|R2)\)", outer) or re.fullmatch(
        r"\(r(,(bl|nr|nb|nl))*\)", inner
    ):
        return "ring"
    if ":" in outer + inner or "?" in outer + inner:
        return None
    return "pseudoring" if "P" in outer or "rs" in inner else None


def degrees(text, scale):
    parts = [abs(float(v)) for v in text.split()]
    return (
        (-1 if text.strip().startswith("-") else 1)
        * scale
        * sum(v / 60**i for i, v in enumerate(parts))
    )


def near(ra, dec, points, arcsec):
    """Indices of (ra, dec) points within a small angle."""
    return np.flatnonzero(
        np.hypot((points[:, 0] - ra) * np.cos(np.radians(dec)), points[:, 1] - dec)
        < arcsec / 3600
    )


def salted(salt, key):
    return int.from_bytes(sha256(f"{salt}|{key}".encode()).digest()[:8], "big") / 2**64


def candidates():
    objects, votes = [], []
    with gzip.open(DATA / TABLES[1], "rt", newline="") as f:
        for r in csv.DictReader(f):
            yes, no = (
                float(r["t06_odd_a14_yes_count"]),
                float(r["t06_odd_a15_no_count"]),
            )
            objects.append((r["dr7objid"], float(r["ra"]), float(r["dec"])))
            votes.append(
                float(r["t08_odd_feature_a19_ring_count"]) == 0
                and yes + no >= 20
                and float(r["t06_odd_a14_yes_fraction"]) <= 0.1
            )
    order = sorted(range(len(objects)), key=lambda i: objects[i][2])
    points = np.array([objects[i][1:] for i in order])
    lines = [
        line.rstrip("\n").split("\t")
        for line in open(DATA / TABLES[0], encoding="utf-8", errors="replace")
        if line.strip() and not line.startswith("#")
    ]
    buta, chosen = set(), []
    for r in (dict(zip(lines[0], line)) for line in lines[3:]):
        ra, dec = degrees(r["RAJ2000"], 15), degrees(r["DEJ2000"], 1)
        start, stop = np.searchsorted(points[:, 1], [dec - 5 / 3600, dec + 5 / 3600])
        strip, ids = points[start:stop], order[start:stop]
        buta.update(ids[i] for i in near(ra, dec, strip, 5))
        match, group = (
            [ids[i] for i in near(ra, dec, strip, 2)],
            ring_group(r["OV"], r["IV"]),
        )
        if match and group:
            chosen.append(
                (objects[min(match)], group, r["OV"].strip(), r["IV"].strip())
            )
    clean = [o for i, o in enumerate(objects) if votes[i] and i not in buta]
    clean.sort(key=lambda o: salted("negative", o[0]))
    chosen += [(o, "non-ring", "", "") for o in clean[:NEGATIVES]]
    return chosen


def read_images(wanted):
    import pyarrow.parquet as pq

    shards = sorted((DATA / "hf").glob("*.parquet"))
    if len(shards) != 7:
        raise ValueError("Expected the seven shards of the pinned dataset revision")
    blobs = {}
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(256, columns=["image"]):
            ids = [Path(name).stem for name in batch["image"].field("path").to_pylist()]
            hits = [i for i, objid in enumerate(ids) if objid in wanted]
            data = batch["image"].field("bytes")
            blobs.update((ids[i], data[i].as_py()) for i in hits)
    return blobs


def prepare(root):
    chosen = candidates()
    blobs = read_images({o[0] for o, *_ in chosen})
    root.mkdir(parents=True)
    kept, hashes, positions, dropped = [], set(), np.empty((0, 2)), Counter()
    # Holdout images are hashed here and not decoded or copied.
    with zipfile.ZipFile(root / "validation.zip", "x") as archive:
        for (objid, ra, dec), group, outer, inner in chosen:
            if objid not in blobs:
                dropped[f"no image: {group}"] += 1
                continue
            digest = sha256(blobs[objid]).hexdigest()
            if digest in hashes or len(near(ra, dec, positions, 5)):
                dropped[f"duplicate: {group}"] += 1
                continue
            hashes.add(digest)
            positions = np.vstack([positions, (ra, dec)])
            split = "validation" if salted("split", objid) < 0.5 else "holdout"
            if split == "validation":
                archive.writestr(objid, blobs[objid])
            kept.append([objid, split, group, outer, inner, digest])
    with (root / "manifest.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["objid", "split", "group", "outer", "inner", "sha256"])
        writer.writerows(kept)
    return {
        "counts": {
            f"{s} {g}": n
            for (s, g), n in sorted(Counter((k[1], k[2]) for k in kept).items())
        },
        "dropped": dict(dropped),
    }


def wilson(k, n):
    if not n:
        return None
    p, z = k / n, 1.959964
    mid, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return {
        "k": k,
        "n": n,
        "rate": p,
        "ci95": [float(v / (1 + z * z / n)) for v in (mid - half, mid + half)],
    }


def auc(positive, negative):
    """Chance that a random positive scores above a random negative. Ties count half."""
    ordered = np.sort(negative)
    below, upto = (
        np.searchsorted(ordered, positive, "left"),
        np.searchsorted(ordered, positive, "right"),
    )
    return float((below + upto).mean() / (2 * len(ordered)))


def view(image, name):
    if name == "full":
        return image
    w, h = image.size
    return image.crop((w // 4, h // 4, w - w // 4, h - h // 4))


def _start(root, rule, split):
    global ARCHIVE, RULES
    ARCHIVE, RULES = zipfile.ZipFile(root / f"{split}.zip"), load_rules([rule])


def _measure(row):
    blob = ARCHIVE.read(row["objid"])
    if sha256(blob).hexdigest() != row["sha256"]:
        raise ValueError(f"Image changed: {row['objid']}")
    image, out = Image.open(io.BytesIO(blob)), []
    for name in VIEWS:
        r = classify(view(image, name), RULES)
        ring = r["rules"][0]
        out.append(
            {
                "objid": row["objid"],
                "group": row["group"],
                "outer": row["outer"],
                "inner": row["inner"],
                "view": name,
                "base": r["base"],
                "circuit": int(bool(ring["circuit_matches"])),
                "final": int(r["prediction"] == ring["rule"]),
                "skipped": ring.get("skipped", ""),
                **{
                    c["feature"]: "" if c["value"] is None else c["value"]
                    for choice in ring["conditions"]
                    for c in choice
                },
            }
        )
    return out


def summarise(rows, spec):
    report = {}
    (limits,) = spec["any"]
    for name in VIEWS:
        part = [r for r in rows if r["view"] == name]
        groups = {
            g: [r for r in part if r["group"] == g]
            for g in ("ring", "pseudoring", "non-ring")
        }
        closed = groups["ring"]
        subsets = groups | {
            "ring, outer closed": [
                r for r in closed if ring_group(r["outer"], "") == "ring"
            ],
            "ring, inner closed": [
                r for r in closed if ring_group("", r["inner"]) == "ring"
            ],
        }
        missed = [r for r in closed if not r["circuit"] and not r["skipped"]]
        measured = {
            g: [r for r in groups[g] if not r["skipped"]] for g in ("ring", "non-ring")
        }
        report[name] = {
            "circuit": {
                g: wilson(sum(r["circuit"] for r in rs), len(rs))
                for g, rs in subsets.items()
            },
            "final": {
                g: wilson(sum(r["final"] for r in rs), len(rs))
                for g, rs in subsets.items()
            },
            "base": {
                g: dict(Counter(r["base"] for r in rs).most_common())
                for g, rs in groups.items()
            },
            "unmeasurable": {
                g: sum(bool(r["skipped"]) for r in rs) for g, rs in groups.items()
            },
            "missed_measurable_rings": len(missed),
            "failing_conditions": {
                k: sum(not limits[k][0] <= r[k] <= limits[k][1] for r in missed)
                for k in limits
            },
            "auc_measurable": {
                k: auc(
                    *(
                        np.array([r[k] for r in measured[g]])
                        for g in ("ring", "non-ring")
                    )
                )
                for k in limits
            },
        }
    return report


def score(root, rule, split):
    spec = json.loads(rule.read_text())
    output = root / f"{split}-{spec['name']}.csv"
    if output.exists():
        raise FileExistsError(f"Already scored: {output}")
    with (root / "manifest.csv").open(newline="") as f:
        jobs = [r for r in csv.DictReader(f) if r["split"] == split]
    archive = root / f"{split}.zip"
    if not archive.exists():
        with zipfile.ZipFile(archive, "x") as z:
            for objid, blob in read_images({r["objid"] for r in jobs}).items():
                z.writestr(objid, blob)
    with Pool(max(1, min(8, (os.cpu_count() or 2) // 2)), _start, (root, rule, split)) as pool:
        rows = [r for pair in pool.imap(_measure, jobs, chunksize=32) for r in pair]
    with output.open("x", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    sources = [
        Path(__file__),
        Path("experiments/circuit_compiler.py"),
        Path("experiments/galaxy_circuit.py"),
        rule,
        Path("docs/RING-EVALUATION.md"),
        root / "manifest.csv",
        output,
    ]
    report = {
        "split": split,
        "rule_sha256": Extension(spec).fingerprint(),
        "sha256": {
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in (Path(os.path.relpath(s)) for s in sources)
        },
        "views": summarise(rows, spec),
    }
    if split == "holdout":
        report["decision"] = decide(report["views"])
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def decide(views):
    """Apply the targets declared in the protocol to the primary view."""
    circuit = views["half"]["circuit"]
    recall, false = circuit["ring"], circuit["non-ring"]
    met = {
        "recall_at_least_half": 2 * recall["k"] >= recall["n"],
        "false_positives_at_most_5_percent": 20 * false["k"] <= false["n"],
    }
    return met | {"passed": all(met.values())}


def evaluate(root, rule):
    """Open the holdout once, for the locked candidate only."""
    if list(root.glob("holdout*.csv")):
        raise FileExistsError("Holdout already opened")
    locked = {}
    for line in (root / "holdout.lock").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        locked[Path(name).resolve()] = digest
    needed = [Path(__file__), Path("experiments/circuit_compiler.py"), Path("experiments/galaxy_circuit.py"),
              Path("docs/RING-EVALUATION.md"), rule, root / "manifest.csv"]
    if missing := [str(p) for p in needed if p.resolve() not in locked]:
        raise ValueError(f"Not locked: {missing}")
    for path, digest in locked.items():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed since locking: {path}")
    return score(root, rule, "holdout")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "validate", "evaluate"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--rule", type=Path, default=Path("examples/galaxy/ring-shoulder.json")
    )
    args = parser.parse_args(argv)
    try:
        if args.step == "prepare":
            result = prepare(args.output_dir)
        elif args.step == "validate":
            result = score(args.output_dir, args.rule, "validation")
        else:
            result = evaluate(args.output_dir, args.rule)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
