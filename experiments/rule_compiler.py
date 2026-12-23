"""Compile JSON rules into fixed threshold layers for any table or image domain."""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

BASIC = ("brightness", "contrast", "saturation", "blue_minus_red", "green_excess", "top_blue", "edge_density")


class MissingMeasurement(ValueError):
    def __init__(self, names):
        self.names = sorted(names)
        super().__init__(f"No such measurement: {', '.join(self.names)}")


def measure_basic(image):
    """General colour and edge measurements on a 32 x 32 centre crop, in units of full brightness."""
    from PIL import Image, ImageOps

    rgb = ImageOps.fit(image.convert("RGB"), (32, 32), method=Image.Resampling.BILINEAR)
    pixels = np.asarray(rgb, dtype=float) / 255
    red, green, blue = np.moveaxis(pixels, 2, 0)
    gray = pixels.mean(axis=2)
    gy, gx = np.gradient(gray)
    return dict(zip(BASIC, map(float, (
        gray.mean(), gray.std(), (pixels.max(axis=2) - pixels.min(axis=2)).mean(), (blue - red).mean(),
        (green - (red + blue) / 2).mean(), (blue - red)[:11].mean(), (np.hypot(gx, gy) > 0.1).mean(),
    )), strict=True))


def _galaxy():
    from experiments import galaxy_circuit

    return galaxy_circuit.FEATURES, galaxy_circuit.measure


# JSON can only choose a source by name. A new image measurement needs reviewed code here.
IMAGES = {"basic-image": lambda: (BASIC, measure_basic), "galaxy-image": _galaxy}


class Circuit:
    """Ordered alternatives as two threshold layers. [a, b] becomes x - a >= 0 and -x + b >= 0."""

    def __init__(self, features, rules):
        self.features, self.names = tuple(features), tuple(name for name, _ in rules)
        self.used = {key for _, bounds in rules for key in bounds}
        if missing := self.used - set(self.features):
            raise MissingMeasurement(missing)
        n = 2 * sum(len(bounds) for _, bounds in rules)
        self.tests = np.zeros((n, len(self.features) + 1))
        self.gates = np.zeros((len(rules), n + 1))
        row = 0
        for index, (_, bounds) in enumerate(rules):
            for key, limits in bounds.items():
                if (not isinstance(limits, list) or len(limits) != 2
                        or any(type(v) not in (int, float) or not abs(v) <= sys.float_info.max for v in limits)
                        or limits[0] > limits[1]):
                    raise ValueError(f"Invalid range for {key}: {limits}")
                self.tests[row:row + 2, self.features.index(key)] = (1, -1)
                self.tests[row:row + 2, -1] = (0. - limits[0], 0. + limits[1])
                self.gates[index, row:row + 2] = 1
                row += 2
            self.gates[index, -1] = -2 * len(bounds)
        self.tests.flags.writeable = self.gates.flags.writeable = False

    def missing(self, values):
        return sorted(key for key in self.used if values.get(key) is None)

    def __call__(self, values):
        """Return the first matching name. Every used measurement must be present."""
        x = [values[key] if key in self.used else 0. for key in self.features] + [1.]
        tests = self.tests @ x >= 0
        matches = np.flatnonzero(self.gates @ np.append(tests, True) >= 0)
        return self.names[matches[0]] if matches.size else None

    def fingerprint(self):
        h = hashlib.sha256(json.dumps([self.features, self.names]).encode())
        for layer in (self.tests, self.gates):
            h.update(layer.astype("<f8", copy=False).tobytes())
        return h.hexdigest()


def _name(value):
    return isinstance(value, str) and value and value == value.strip() and value != "*"


def _fields(spec, names, what):
    if not isinstance(spec, dict) or set(spec) != set(names):
        raise ValueError(f"A {what} must contain exactly: {', '.join(names)}")


class Domain:
    def __init__(self, spec, patches=()):
        _fields(spec, ("name", "source", "features", "classes", "rules"), "domain")
        features, classes, rules = spec["features"], spec["classes"], spec["rules"]
        if not _name(spec["name"]):
            raise ValueError("A domain needs a name")
        if not isinstance(features, dict) or not features or not all(
                _name(k) and isinstance(v, str) and v.strip() for k, v in features.items()):
            raise ValueError("features must map each measurement to its meaning and unit")
        if (not isinstance(classes, list) or not classes or not all(map(_name, classes))
                or len(set(classes)) != len(classes)):
            raise ValueError("classes must be a list of unique names")
        self.measure = None
        if spec["source"] in list(IMAGES):
            available, self.measure = IMAGES[spec["source"]]()
            if unknown := set(features) - set(available):
                raise MissingMeasurement(unknown)
        elif spec["source"] != "csv":
            raise ValueError(f"Unknown source: {spec['source']}. Use csv, {', '.join(IMAGES)}")
        if not isinstance(rules, list) or not rules:
            raise ValueError("rules must be a non-empty list")
        for rule in rules:
            _fields(rule, ("class", "when"), "base rule")
            if rule["class"] not in classes or not isinstance(rule["when"], dict):
                raise ValueError(f"Invalid base rule: {rule}")
        self.name, self.features, self.classes = spec["name"], features, tuple(classes)
        self.base = Circuit(features, [(rule["class"], rule["when"]) for rule in rules])
        self.patches, taken = [], set(classes)
        for patch in patches:
            _fields(patch, ("name", "parent", "any"), "patch")
            name, parent, choices = patch["name"], patch["parent"], patch["any"]
            if not _name(name) or name in taken:
                raise ValueError(f"Invalid or duplicate class: {name}")
            if parent != "*" and parent not in classes:
                raise ValueError(f"Unknown base class: {parent}")
            if not isinstance(choices, list) or not choices or not all(isinstance(c, dict) and c for c in choices):
                raise ValueError("any must be a non-empty list of non-empty rules")
            self.patches.append((parent, choices, Circuit(features, [(name, bounds) for bounds in choices])))
            taken.add(name)

    def predict(self, values, explain=False):
        """Refine the base class with the first matching patch. A missing base measurement gives no answer."""
        result = {"base": None, "prediction": None}
        if missing := self.base.missing(values):
            return result | {"reason": f"missing or invalid: {', '.join(missing)}"}
        base = prediction = self.base(values)
        won, notes = False, []
        for parent, choices, circuit in self.patches:
            note = {"rule": circuit.names[0], "parent_matches": parent in ("*", base), "circuit_matches": None,
                    "selected": False}
            if missing := circuit.missing(values):
                note["skipped"] = f"missing or invalid: {', '.join(missing)}"
            else:
                note["circuit_matches"] = circuit(values) is not None
                if not won and note["parent_matches"] and note["circuit_matches"]:
                    won, prediction, note["selected"] = True, circuit.names[0], True
            notes.append(note | {"conditions": [
                {key: {"value": values.get(key), "range": limits} for key, limits in bounds.items()}
                for bounds in choices]})
        result = {"base": base, "prediction": prediction}
        if prediction is None:
            result["reason"] = "no rule matched"
        elif skipped := [f"{n['rule']} skipped, {n['skipped']}" for n in notes if "skipped" in n]:
            result["reason"] = "; ".join(skipped)
        return result | ({"rules": notes} if explain else {})

    def record(self):
        def layers(circuit):
            return {"sha256": circuit.fingerprint(), "tests": circuit.tests.tolist(), "gates": circuit.gates.tolist()}

        return {"domain": self.name, "features": self.features, "base": layers(self.base),
                "patches": [{"name": c.names[0], "parent": parent} | layers(c) for parent, _, c in self.patches]}


def load_json(path):
    def unique_fields(items):
        fields = dict(items)
        if len(fields) != len(items):
            raise ValueError(f"Duplicate key in {path}")
        return fields

    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_fields)


def load_domain(path, patches=()):
    return Domain(load_json(path), [load_json(p) for p in patches])


def number(text):
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def read_rows(domain, path, label=None):
    """Yield (row number, measurements, label). Only declared columns become measurements."""
    if label in domain.features:
        raise ValueError(f"The label column {label} is also a measurement")
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if not header or len(set(header)) != len(header):
            raise ValueError("The CSV needs a header with unique column names")
        wanted = [*domain.features, *([label] if label is not None else [])]
        if absent := [name for name in wanted if name not in header]:
            raise ValueError(f"Missing CSV columns: {', '.join(absent)}")
        for cells in reader:
            if not cells:
                continue
            if len(cells) != len(header):
                raise ValueError(f"Line {reader.line_num} has {len(cells)} cells, expected {len(header)}")
            row = dict(zip(header, cells))
            yield reader.line_num, {k: number(row[k]) for k in domain.features}, row.get(label)


def score(pairs):
    """Count agreement with labels after every prediction is made. Blank labels are not scored."""
    unlabelled = sum(not truth for truth, _ in pairs)
    pairs = [(truth, called) for truth, called in pairs if truth]
    totals, hits = Counter(t for t, _ in pairs), Counter(t for t, p in pairs if t == p)
    called = Counter(p for _, p in pairs)
    return {"n": len(pairs), "correct": sum(hits.values()), "unanswered": called[None],
            "unlabelled": unlabelled,
            "classes": {name: {"actual": totals[name], "predicted": called[name], "correct": hits[name]}
                        for name in sorted(set(totals) | set(called) - {None})}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", type=Path, help="Domain JSON")
    parser.add_argument("input", type=Path, nargs="+", help="One CSV for a csv domain, or image files")
    parser.add_argument("--patch", type=Path, action="append", default=[], help="JSON class rule (repeatable)")
    parser.add_argument("--explain", action="store_true", help="Show conditions and compiled matrices")
    parser.add_argument("--score", metavar="COLUMN", help="Compare CSV predictions with this label column")
    args = parser.parse_args(argv)
    try:
        domain = load_domain(args.domain, args.patch)
        if domain.measure is None:
            if len(args.input) != 1:
                raise ValueError("A csv domain takes one CSV file")
            rows = list(read_rows(domain, args.input[0], args.score))
        else:
            if args.score:
                raise ValueError("--score needs a csv domain")
            from PIL import Image

            rows = []
            for path in args.input:
                with Image.open(path) as image:
                    values = domain.measure(image)
                rows.append((str(path), {k: values[k] for k in domain.features}, None))
    except MissingMeasurement as error:
        print(json.dumps({"status": "needs_measurement", "missing": error.names}, ensure_ascii=False))
        return 2
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    results = [(row, domain.predict(values, args.explain), values, label) for row, values, label in rows]
    if args.explain:
        print(json.dumps({"compiled": domain.record()}, ensure_ascii=False))
    for row, result, values, _ in results:
        print(json.dumps({"row": row} | result | {"features": values}, ensure_ascii=False, allow_nan=False))
    if args.score:
        print(json.dumps({"score": score([(label, r["prediction"]) for _, r, _, label in results])},
                         ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
