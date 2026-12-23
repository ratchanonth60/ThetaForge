"""Build an SDSS photometry table and score published colour cuts on its validation half."""

import argparse
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from experiments.rule_compiler import load_domain, number, read_rows

DATA = Path("data/sdss16")
DOMAIN = Path("examples/domains/sdss.json")
BRIGHT = Path("examples/domains/sdss-bright.json")
PROTOCOL = Path("docs/SDSS-RULES.md")
LABELS = ("STAR", "GALAXY", "QSO")
ROWS = 20000


def salted(salt, key):
    return sha256(f"{salt}|{key}".encode()).hexdigest()


def measurements(row):
    """Colours and margins from one catalogue row. A value that cannot be computed stays blank."""
    m = {k: number(row[f"{k}pmag"]) for k in "ugriz"}

    def linear(*terms, constant=0.0):
        if any(m[k] is None for k, _ in terms):
            return ""
        return round(sum(m[k] * w for k, w in terms) + constant, 6)

    return {
        "photo_type": row["class"].strip(),
        "u_g": linear(("u", 1), ("g", -1)),
        "g_r": linear(("g", 1), ("r", -1)),
        "r_i": linear(("r", 1), ("i", -1)),
        "i_z": linear(("i", 1), ("z", -1)),
        "u": linear(("u", 1)),
        "g": linear(("g", 1)),
        "err_u": row["e_upmag"].strip(),
        "err_g": row["e_gpmag"].strip(),
        "err_i": row["e_ipmag"].strip(),
        "gri_margin": linear(("g", 0.44), ("r", -1.44), ("i", 1), constant=-0.358),
        "riz_margin": linear(("r", 0.52), ("i", -1.52), ("z", 1), constant=-0.412),
        "ugr_margin": linear(("u", 0.44), ("g", -1.44), ("r", 1), constant=-0.56),
    }


def prepare(root):
    tiles = sorted(DATA.glob("t*.tsv"))
    if len(tiles) != 16:
        raise ValueError("Expected 16 sky tiles")
    objects, dropped = {}, Counter()
    for tile in tiles:
        lines = [
            x.split("\t")
            for x in tile.read_text().splitlines()
            if x.strip() and x[0] != "#"
        ]
        for cells in lines[3:]:
            row = dict(zip(lines[0], cells, strict=True))
            if row["spCl"].strip() not in LABELS or row["f_zsp"].strip() != "0":
                dropped["no clean class"] += 1
            elif row["objID"] in objects:
                dropped["duplicate"] += 1
            else:
                objects[row["objID"]] = row
    chosen = sorted(objects, key=lambda k: salted("sample", k))[:ROWS]
    root.mkdir(parents=True)
    counts = {}
    for split in ("validation", "holdout"):
        rows = [
            objects[k]
            for k in chosen
            if (salted("split", k) < "8") == (split == "validation")
        ]
        with (root / f"{split}.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["objID", *measurements(rows[0]), "spCl"])
            writer.writerows(
                [r["objID"], *measurements(r).values(), r["spCl"].strip()] for r in rows
            )
        counts[split] = Counter(r["spCl"].strip() for r in rows)
    return {"available": len(objects), "dropped": dropped, "counts": counts}


def wilson(k, n):
    if not n:
        return None
    p, z = k / n, 1.959964
    mid, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return {
        "k": int(k),
        "n": int(n),
        "rate": p,
        "ci95": [float(v / (1 + z * z / n)) for v in (mid - half, mid + half)],
    }


def summarise(truth, called):
    pairs = Counter(zip(truth, called))
    return {
        "accuracy": wilson(sum(pairs[c, c] for c in LABELS), len(truth)),
        "unanswered": sum(c is None for c in called),
        "recall": {c: wilson(pairs[c, c], truth.count(c)) for c in LABELS},
        "precision": {c: wilson(pairs[c, c], called.count(c)) for c in LABELS},
        "confusion": {
            t: {str(c): pairs[t, c] for c in (*LABELS, None)} for t in LABELS
        },
    }


def validate(root):
    output = root / "validation.json"
    if output.exists():
        raise FileExistsError("Validation already scored in this directory")
    domain = load_domain(DOMAIN)
    table = root / "validation.csv"
    report = compare(domain, list(read_rows(domain, table, "spCl")))
    report["sha256"] = {
        str(p): sha256(p.read_bytes()).hexdigest()
        for p in (
            Path("experiments/sdss_rules.py"),
            Path("experiments/rule_compiler.py"),
            DOMAIN,
            PROTOCOL,
            table,
            root / "holdout.csv",
        )
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def compare(domain, rows):
    """Score the rules and both comparisons on the same rows, then apply the criterion."""
    truth = [label for *_, label in rows]
    called = [domain.predict(values)["prediction"] for _, values, _ in rows]
    shape = ["GALAXY" if v["photo_type"] == 3 else "STAR" for _, v, _ in rows]
    common = Counter(truth).most_common(1)[0][0]
    report = {
        "rules": summarise(truth, called),
        "morphology_only": summarise(truth, shape),
        "most_common": {"class": common, "accuracy": truth.count(common) / len(truth)},
    }
    quasar = [report["rules"][k]["QSO"] for k in ("precision", "recall")]
    accuracy = report["rules"]["accuracy"]["rate"]
    report["success"] = bool(
        all(q and q["rate"] >= 0.5 for q in quasar)
        and accuracy > report["most_common"]["accuracy"]
        and accuracy > report["morphology_only"]["accuracy"]["rate"]
    )
    return report


def bright(root, split):
    """Score the bright-only rules. The holdout opens once, behind an intact lock."""
    output, table = root / f"bright-{split}.json", root / f"{split}.csv"
    if output.exists():
        raise FileExistsError(f"Already scored: {output}")
    if split == "holdout":
        locked = {}
        for line in (root / "bright.lock").read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            locked[Path(name).resolve()] = digest
        needed = (
            Path(__file__),
            Path("experiments/rule_compiler.py"),
            BRIGHT,
            PROTOCOL,
            table,
        )
        for path in needed:
            if locked.get(path.resolve()) != sha256(path.read_bytes()).hexdigest():
                raise ValueError(f"Not locked or changed: {path}")
    domain = load_domain(BRIGHT)
    with table.open(newline="") as f:
        source = list(csv.DictReader(f))
    derived = root / f"bright-{split}.csv"
    with derived.open("w", newline="") as f:
        writer = csv.DictWriter(f, [*source[0], "i"])
        writer.writeheader()
        for row in source:
            g, g_r, r_i = (number(row[k]) for k in ("g", "g_r", "r_i"))
            known = None not in (g, g_r, r_i)
            writer.writerow(row | {"i": round(g - g_r - r_i, 6) if known else ""})
    rows = list(read_rows(domain, derived, "spCl"))
    inside, outside = [], []
    for row in rows:
        i = row[1]["i"]
        (inside if i is not None and 15 <= i <= 19.1 else outside).append(row)
    if any(domain.predict(values)["prediction"] for _, values, _ in outside):
        raise ValueError("A row outside the magnitude limits was answered")
    report = {
        "split": split,
        "rows": len(rows),
        "in_scope": len(inside),
        "in_scope_by_class": Counter(label for *_, label in inside),
        "all_by_class": Counter(label for *_, label in rows),
        **compare(domain, inside),
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", choices=("prepare", "validate", "bright-validation", "bright-holdout")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.step.startswith("bright-"):
            result = bright(args.output_dir, args.step.removeprefix("bright-"))
        elif args.step == "prepare":
            result = prepare(args.output_dir)
        else:
            result = validate(args.output_dir)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
