"""Compile JSON class rules, including rules on added measurements, around the frozen galaxy circuit."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from experiments import galaxy_circuit as galaxy

FLOOR = 8 / 255
STEP = 1.25
CONTRAST = 0.1
SECTORS = 16
# Eight rays per sector and eight radii per band, each at the centre of its cell.
RAYS = (np.arange(SECTORS * 8) + 0.5) * (2 * np.pi / (SECTORS * 8))
BANDS = STEP ** ((np.arange(24) + 0.5) / 8 - 1.5)


class MissingMeasurement(ValueError):
    def __init__(self, names):
        self.names = sorted(names)
        super().__init__(f"No such measurement: {', '.join(self.names)}")


def measure_ring(image):
    """Return (values, None), or (None, reason) when a ring cannot be measured."""
    rgb = ImageOps.fit(image.convert("RGB"), (96, 96), method=Image.Resampling.BILINEAR)
    light = np.asarray(rgb.convert("L").filter(ImageFilter.GaussianBlur(1)), dtype=float) / 255
    light = light - np.median(light[galaxy.R2 > 40**2])
    mass = np.where((galaxy.R2 < 40**2) & (light > FLOOR), light, 0)
    total = mass.sum()
    if not total:
        return None, "no signal above the sky"
    cx, cy = (galaxy.X * mass).sum() / total, (galaxy.Y * mass).sum() / total
    x, y = galaxy.X - cx, galaxy.Y - cy
    ratio, angle = galaxy._shape(x, y, mass)
    ratio = max(ratio, 0.1)
    c, s = np.cos(angle), np.sin(angle)
    scale = np.sqrt((mass * ((c * x + s * y) ** 2 + ((c * y - s * x) / ratio) ** 2)).sum() / total)

    smallest = 2 / (ratio * (STEP**0.5 - STEP**-0.5))
    largest = min(40, 47 - np.hypot(cx, cy)) / STEP**1.5
    radii = scale * STEP ** (np.arange(-2, 40) / 2)
    radii = radii[(radii >= smallest) & (radii <= largest)]
    if not radii.size:
        return None, "no ring radius is both resolved and inside the crop"

    points = radii[:, None, None] * BANDS[:, None] * (np.cos(RAYS) + 1j * ratio * np.sin(RAYS)) * np.exp(1j * angle)
    column = np.rint(points.real + cx + 47.5).astype(int)
    row = np.rint(points.imag + cy + 47.5).astype(int)
    # Mean brightness by radius, band (inner, middle, outer) and sector.
    sectors = light[row, column].reshape(len(radii), 3, 8, SECTORS, 8).mean(axis=(2, 4))
    bands = sectors.mean(axis=2)
    lit = bands[:, 1] > FLOOR
    if not lit.any():
        return None, "no signal in any middle band"
    best = np.argmax(np.where(lit, bands[:, 1] - np.maximum(bands[:, 0], bands[:, 2]), -np.inf))
    # A band can be darker than the median sky. Count it as unlit so contrast stays at most 1.
    inner, middle, outer = bands[best]
    a, b, d = sectors[best]
    ridge = (b > FLOOR) & (b - np.maximum(a, d) >= CONTRAST * b)
    run = longest = 0
    for bright in np.tile(ridge, 2):
        run = run + 1 if bright else 0
        longest = max(longest, run)
    return {"ring_inner_contrast": float((middle - max(inner, 0)) / middle),
            "ring_outer_contrast": float((middle - max(outer, 0)) / middle),
            "ring_coverage": min(longest, SECTORS) / SECTORS}, None


def measure_shoulder(image):
    """Measure a ring as a dip then a ridge against the local log-linear trend of the galaxy's light."""
    rgb = ImageOps.fit(image.convert("RGB"), (96, 96), method=Image.Resampling.BILINEAR)
    light = np.asarray(rgb.convert("L").filter(ImageFilter.GaussianBlur(1)), dtype=float) / 255
    light = light - np.median(light[galaxy.R2 > 40**2])
    middle = galaxy.R2 < 12**2
    peak = light[middle].max()
    if peak <= FLOOR:
        return None, "no central signal above the sky"
    # Centre on the nucleus, then take the shape of the faint outer contour from point-symmetric light.
    core = np.maximum(light - 0.6 * peak, 0) * middle
    dx, dy = (round(2 * (axis * core).sum() / core.sum()) for axis in (galaxy.X, galaxy.Y))
    x, y = galaxy.X - dx / 2, galaxy.Y - dy / 2
    symmetric = np.minimum(light, np.roll(light[::-1, ::-1], (dy, dx), axis=(0, 1))) * (np.hypot(x, y) < 40)
    contour = symmetric >= max(0.15 * peak, FLOOR)
    if not contour.any():
        return None, "no symmetric light around the nucleus"
    ratio, angle = galaxy._shape(x, y, contour)
    ratio = max(ratio, 0.1)

    width = STEP**0.5 - STEP**-0.5
    smallest = 2 / (ratio * width)
    largest = min(40, 47 - np.hypot(dx, dy) / 2) / (1 + 1.5 * width)
    if smallest > largest:
        return None, "no ring radius is both resolved and inside the crop"
    radii = smallest * STEP ** (np.arange(1 + int(2 * np.log(largest / smallest) / np.log(STEP))) / 2)
    # Four contiguous bands of equal width, centred at r-2w, r-w, r and r+w.
    offsets = 1 + width * ((np.arange(32) + 0.5) / 8 - 2.5)
    points = radii[:, None, None] * offsets[:, None] * (np.cos(RAYS) + 1j * ratio * np.sin(RAYS)) * np.exp(1j * angle)
    column = np.rint(points.real + dx / 2 + 47.5).astype(int)
    row = np.rint(points.imag + dy / 2 + 47.5).astype(int)
    sectors = light[row, column].reshape(len(radii), 4, 8, SECTORS, 8).mean(axis=(2, 4))
    brightness = np.maximum(sectors, FLOOR)
    lit = sectors[:, 2].mean(axis=1) > FLOOR
    if not lit.any():
        return None, "no signal in any ridge band"
    a, b, c, d = np.moveaxis(np.log(brightness), 1, 0)
    bends = np.stack([(a + c) / 2 - b, c - (b + d) / 2])
    # Standard error over sectors, with one grey level per sector as the least possible scatter.
    level = 1 / 255 / brightness[:, 2].mean(axis=1)
    error = np.hypot(bends.std(axis=2, ddof=1), level) / SECTORS**0.5
    dip, ridge = bends.mean(axis=2) / error
    best = np.argmax(np.where(lit, np.minimum(dip, ridge), -np.inf))
    strength = bends[:, best].sum(axis=0)
    closed = strength >= max(strength.mean() / 2, 0)
    return {"ring_dip": float(dip[best]), "ring_ridge": float(ridge[best]),
            "ring_closure": float(closed.mean())}, None


# Bump the version whenever the formula or a constant above changes. It is part of the compiled hash.
MEASUREMENTS = {"ring_inner_contrast": 2, "ring_outer_contrast": 2, "ring_coverage": 1,
                "ring_dip": 2, "ring_ridge": 2, "ring_closure": 2}
SOURCES = {measure_ring: ("ring_inner_contrast", "ring_outer_contrast", "ring_coverage"),
           measure_shoulder: ("ring_dip", "ring_ridge", "ring_closure")}
KNOWN = galaxy.FEATURES + tuple(MEASUREMENTS)


class Extension:
    """The two threshold layers of galaxy.Circuit, over only the measurements one rule uses."""

    def __init__(self, spec):
        self.name, self.parent = spec["name"], spec["parent"]
        choices = spec["any"]
        self.features = tuple(k for k in KNOWN if any(k in bounds for bounds in choices))
        n = 2 * sum(map(len, choices))
        self.tests = np.zeros((n, len(self.features) + 1))
        self.gates = np.zeros((len(choices), n + 1))
        row = 0
        for index, bounds in enumerate(choices):
            for key in (k for k in self.features if k in bounds):
                low, high = bounds[key]
                self.tests[row:row + 2, self.features.index(key)] = (1, -1)
                self.tests[row:row + 2, -1] = (0. - low, 0. + high)
                self.gates[index, row:row + 2] = 1
                row += 2
            self.gates[index, -1] = -2 * len(bounds)
        self.tests.flags.writeable = self.gates.flags.writeable = False

    def __call__(self, values):
        tests = self.tests @ [*(values[k] for k in self.features), 1.] >= 0
        return bool((self.gates @ np.append(tests, True) >= 0).any())

    def record(self):
        return {"name": self.name, "parent": self.parent, "features": self.features,
                "versions": {k: MEASUREMENTS[k] for k in self.features if k in MEASUREMENTS},
                "tests": self.tests.tolist(), "gates": self.gates.tolist()}

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.record(), sort_keys=True).encode()).hexdigest()


def _stand_in(spec):
    """Give the original compiler a spec it can validate: added measurements become ranges on "peak"."""
    if not isinstance(spec, dict) or not isinstance(spec.get("any"), list):
        return spec
    choices = []
    for bounds in spec["any"]:
        if not isinstance(bounds, dict):
            return spec
        missing = set(bounds) - set(KNOWN)
        if missing:
            raise MissingMeasurement(missing)
        added = [{"peak": limits} for key, limits in bounds.items() if key in MEASUREMENTS]
        rest = {key: limits for key, limits in bounds.items() if key not in MEASUREMENTS}
        choices += added + ([rest] if rest or not added else [])
    return spec | {"any": choices}


def compile_rules(specs):
    """Return (original, extended) lists of (spec, compiled rule). Original rules keep their old matrices."""
    specs = list(specs)
    original, extended = [], []
    # One call checks structure, parents, limits and name clashes across both groups.
    for spec, patch in zip(specs, galaxy.compile_patches(map(_stand_in, specs)), strict=True):
        if any(key in MEASUREMENTS for bounds in spec["any"] for key in bounds):
            extended.append((spec, Extension(spec)))
        else:
            original.append((spec, patch))
    return original, extended


def load_rules(paths):
    def unique_fields(items):
        fields = dict(items)
        if len(fields) != len(items):
            raise ValueError("Duplicate key in class rule")
        return fields

    return compile_rules(json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
                         for p in paths)


def _conditions(spec, values):
    return [[{"feature": key, "value": values.get(key), "range": limits,
              "passed": limits[0] <= values[key] <= limits[1] if key in values else None}
             for key, limits in bounds.items()] for bounds in spec["any"]]


def classify(image, rules=((), ())):
    """Run the original circuit unchanged, then let the first matching extension refine an unmatched result."""
    original, extended = rules
    values = galaxy.measure(image)
    base = galaxy.BASE(values)
    before = prediction = galaxy.predict(values, [patch for _, patch in original])
    explanations = []
    winner = before if before != base else None
    for spec, (parent, circuit) in original:
        explanations.append({"rule": spec["name"], "circuit_matches": circuit(values) is not None,
                             "parent_matches": parent in (base, "*"), "selected": spec["name"] == winner,
                             "conditions": _conditions(spec, values)})
    used = {name for _, circuit in extended for name in circuit.features}
    reasons = {}
    for source, names in SOURCES.items():
        if used & set(names):
            added, reason = source(image)
            values = values | (added or {})
            reasons |= dict.fromkeys(names, reason) if reason else {}
    for spec, circuit in extended:
        entry = {"rule": circuit.name, "circuit_matches": None, "parent_matches": circuit.parent in (base, "*"),
                 "selected": False}
        missing = {reasons[name] for name in circuit.features if name in reasons}
        if missing:
            entry["skipped"] = "; ".join(sorted(missing))
        else:
            entry["circuit_matches"] = circuit(values)
            if winner is None and entry["parent_matches"] and entry["circuit_matches"]:
                winner = prediction = circuit.name
                entry["selected"] = True
        explanations.append(entry | {"conditions": _conditions(spec, values)})
    return {"base": base, "before": before, "prediction": prediction, "features": values, "rules": explanations}


def records(rules):
    original, extended = rules
    return {"base_sha256": galaxy.BASE.fingerprint(), "rules": [
        {"name": spec["name"], "parent": parent, "features": galaxy.FEATURES, "versions": {},
         "tests": c.tests.tolist(), "gates": c.gates.tolist(), "sha256": c.fingerprint(), "source": spec}
        for spec, (parent, c) in original
    ] + [c.record() | {"sha256": c.fingerprint(), "source": spec} for spec, c in extended]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--patch", type=Path, action="append", default=[], help="JSON class rule (repeatable)")
    parser.add_argument("--explain", action="store_true", help="Show every condition and the compiled matrices")
    args = parser.parse_args(argv)
    try:
        rules = load_rules(args.patch)
        with Image.open(args.image) as image:
            result = classify(image, rules)
    except MissingMeasurement as error:
        print(json.dumps({"status": "needs_measurement", "missing": error.names}, ensure_ascii=False))
        return 2
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.explain:
        result["compiled"] = records(rules)
    else:
        del result["rules"]
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
