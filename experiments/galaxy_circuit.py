"""Classify a centred galaxy cutout using hand-written threshold neurons."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps


CLASSES = ("problem", "merger", "round", "in-between", "cigar", "edge-on", "spiral")
FEATURES = ("peak", "sky", "width", "chroma", "defect", "spikes", "offset", "axis_ratio", "asymmetry",
            "companion", "texture", "blue_rim", "diskiness", "inner_ellipticity", "ellipticity_drop",
            "twist_deg", "inner_twist_deg", "winding")
Y, X = np.mgrid[-48:48, -48:48] + 0.5
R2 = X * X + Y * Y
ANGLES = np.deg2rad(np.arange(0, 360, 2))[:, None]
RAYS = np.arange(12, 36) * np.array([np.sin(ANGLES), np.cos(ANGLES)])
PHASE = np.arange(64) * (2 * np.pi / 64)
RINGS = 6 * 1.25 ** np.arange(8)[:, None] * np.exp(1j * PHASE)


def _shape(x, y, mass):
    """Minor/major axis ratio and orientation from the two second moments."""
    xx, yy, xy = (mass * x * x).sum(), (mass * y * y).sum(), (mass * x * y).sum()
    spread = np.hypot(xx - yy, 2 * xy)
    ratio = np.sqrt(max(xx + yy - spread, 0) / max(xx + yy + spread, 1e-9))
    return ratio, 0.5 * np.arctan2(2 * xy, xx - yy)


def _spikes(gray, dx, dy):
    """Euclid diffraction gives six bright rays 60 degrees apart. Require four of six."""
    i, j = np.rint(RAYS + 47.5 + np.array([dy, dx])[:, None, None] / 2).astype(int)
    rays = gray[i, j].mean(axis=1)
    ridges = rays - (np.roll(rays, 3) + np.roll(rays, -3)) / 2
    # At this resolution a one-pixel offset can move a ray into the next bin.
    ridges = np.maximum.reduce([ridges, np.roll(ridges, 1), np.roll(ridges, -1)])
    return np.sort(ridges.reshape(6, 30), axis=0)[2].max()


def _twist(a, b):
    return abs((np.degrees(a - b) + 90) % 180 - 90)


def _winding(light, dx, dy, ratio, theta):
    """Track the two-arm Fourier component as radius increases on the projected disk."""
    points = (RINGS.real + 1j * ratio * RINGS.imag) * np.exp(1j * theta)
    x = np.rint(points.real + 47.5 + dx / 2).astype(int)
    y = np.rint(points.imag + 47.5 + dy / 2).astype(int)
    rings = light[y, x]
    # Measure contrast relative to each ring, with a floor to avoid amplifying sky noise.
    arms = 2 * (rings @ np.exp(2j * PHASE)) / np.maximum(rings.sum(axis=1), len(PHASE) / 4)
    return np.sqrt(abs(np.mean((arms[1:] * arms[:-1].conj()).imag)))


def measure(image):
    """Every measurement depends only on the current RGB cutout."""
    rgb = ImageOps.fit(image.convert("RGB"), (96, 96), method=Image.Resampling.BILINEAR)
    gray = rgb.convert("L")
    pixels = np.asarray(gray, dtype=float) / 255
    light = np.asarray(gray.filter(ImageFilter.GaussianBlur(1)), dtype=float) / 255
    defect = np.count_nonzero((np.abs(pixels - light) > 0.125) & (R2 > 24**2)) / 96
    sky = np.median(light[R2 > 40**2])
    peak = max(0., light[R2 < 12**2].max() - sky)
    light = np.clip((light - sky) / max(peak, 1 / 255), 0, 1)

    # A half-pixel centre gives an exact 180 degree reflection on the pixel grid.
    core = np.maximum(light - 0.6, 0) * (R2 < 12**2)
    dx, dy = (round(2 * (axis * core).sum() / max(core.sum(), 1e-9)) for axis in (X, Y))
    x, y = X - dx / 2, Y - dy / 2
    r2 = x * x + y * y
    opposite = np.roll(light[::-1, ::-1], (dy, dx), axis=(0, 1))
    disk = r2 < 30**2
    symmetric = np.minimum(light, opposite) * disk
    width = np.sqrt((symmetric >= 0.5).sum() / np.pi) / 48
    ratio, theta = _shape(x, y, np.clip(symmetric - 0.125, 0, 0.375))
    # A bar can be narrower or wider than the half-maximum contour.
    contours = [_shape(x, y, symmetric >= level) for level in (0.8, 0.65, 0.5, 0.35)]
    index = 1 + np.argmin([q for q, _ in contours[1:]])
    inner, angle = contours[index]
    core_angle = contours[index - 1][1]
    outer, outer_angle = _shape(x, y, symmetric >= 0.15)
    winding = _winding(light, dx, dy, ratio, theta)

    # Suppress unrelated neighbours when the intervening pixels are dark sky.
    midpoint = light[np.rint(47.5 + dy / 2 + y / 2).astype(int),
                     np.rint(47.5 + dx / 2 + x / 2).astype(int)]
    connected = disk & (midpoint > 0.125)
    flux = light * connected * (light > 0.1)
    reverse = np.roll(flux[::-1, ::-1], (dy, dx), axis=(0, 1))
    asymmetry = np.abs(flux - reverse).sum() / max(flux.sum(), 1e-9)
    companion = np.maximum(light - np.maximum(midpoint, opposite), 0)[connected].max(initial=0)

    # A smooth ellipse has little change in brightness along its own isophotes.
    c, s = np.cos(theta), np.sin(theta)
    gy, gx = np.gradient(light)
    u, v = c * x + s * y, c * y - s * x
    q = max(ratio, 0.1)
    tangent = q * u * (c * gy - s * gx) - v / q * (c * gx + s * gy)
    radial = x * gx + y * gy
    band = (symmetric > 0.15) & (symmetric < 0.75)
    texture = np.abs(tangent[band]).sum() / max(np.hypot(radial[band], tangent[band]).sum(), 1e-9)
    # The fourth angular harmonic is zero for a filled ellipse and positive for pointed ends.
    u2, v2 = u[band] ** 2, (v[band] / q) ** 2
    diskiness = (1 - 8 * u2 * v2 / np.maximum((u2 + v2) ** 2, 1e-9)).sum() / max(1, len(u2))
    red, _, blue = np.asarray(rgb, dtype=float).transpose(2, 0, 1) / 255
    chroma = np.abs(blue - red).max()
    rim = band & (symmetric < 0.4)
    blue_rim = (blue - red)[rim].sum() / max(1, rim.sum())
    return dict(zip(FEATURES, map(float, (
        peak, sky, width, chroma, defect, _spikes(pixels, dx, dy), np.hypot(dx, dy) / 96,
        ratio, asymmetry, companion, texture, blue_rim, diskiness, 1 - inner, outer - inner,
        _twist(angle, outer_angle), _twist(angle, core_angle), winding,
    )), strict=True))


class Circuit:
    """Compile ordered alternatives into two fixed, binary threshold layers."""

    def __init__(self, rules):
        self.names = tuple(name for name, _ in rules)
        n = 2 * sum(len(bounds) for _, bounds in rules)
        self.tests = np.zeros((n, len(FEATURES) + 1))
        self.gates = np.zeros((len(rules), n + 1))
        row = 0
        for index, (_, bounds) in enumerate(rules):
            for key, limits in bounds.items():
                if (key not in FEATURES or not isinstance(limits, (list, tuple)) or len(limits) != 2
                        or any(type(v) not in (int, float) or not abs(v) <= sys.float_info.max for v in limits)
                        or limits[0] > limits[1]):
                    raise ValueError(f"Invalid range for {key}: {limits}")
                self.tests[row:row + 2, FEATURES.index(key)] = (1, -1)
                self.tests[row:row + 2, -1] = (-limits[0], limits[1])
                self.gates[index, row:row + 2] = 1
                row += 2
            self.gates[index, -1] = -2 * len(bounds)
        self.tests.flags.writeable = self.gates.flags.writeable = False

    def __call__(self, values):
        x = [values[key] for key in FEATURES] + [1.]
        tests = self.tests @ x >= 0
        matches = np.flatnonzero(self.gates @ np.append(tests, True) >= 0)
        return self.names[matches[0]] if matches.size else None

    def fingerprint(self):
        h = hashlib.sha256(json.dumps([FEATURES, self.names]).encode())
        for layer in (self.tests, self.gates):
            h.update(layer.astype("<f8", copy=False).tobytes())
        return h.hexdigest()


BASE = Circuit([
    ("problem", {"peak": [0, 0.25]}),
    ("problem", {"width": [0, 0.08]}),
    ("problem", {"sky": [0.125, 1]}),
    ("problem", {"chroma": [0.5, 1]}),
    ("problem", {"defect": [0.25, 96]}),
    ("problem", {"spikes": [0.03125, 1], "axis_ratio": [0.7, 1]}),
    ("problem", {"spikes": [0.015625, 1], "width": [0, 0.125], "axis_ratio": [0.8, 1]}),
    ("merger", {"companion": [0.35, 1]}),
    ("merger", {"asymmetry": [0.35, 2]}),
    ("edge-on", {"axis_ratio": [0, 0.25]}),
    ("edge-on", {"axis_ratio": [0, 0.5], "texture": [0.25, 1]}),
    ("edge-on", {"axis_ratio": [0, 0.5], "diskiness": [0.05, 1]}),
    ("edge-on", {"axis_ratio": [0, 1 / 3], "asymmetry": [1 / 6, 2]}),
    ("edge-on", {"axis_ratio": [0, 0.4], "ellipticity_drop": [-1, -0.1]}),
    ("cigar", {"axis_ratio": [0, 0.5]}),
    ("spiral", {"texture": [0.25, 1]}),
    ("spiral", {"blue_rim": [0.08, 1], "asymmetry": [0.125, 1]}),
    ("spiral", {"winding": [0.1, 2]}),
    ("spiral", {"width": [1 / 6, 1], "ellipticity_drop": [0.2, 1]}),
    ("round", {"axis_ratio": [0.8, 1]}),
    ("in-between", {}),
])


def compile_patches(specs):
    names = set(CLASSES)
    patches = []
    for spec in specs:
        if not isinstance(spec, dict) or set(spec) != {"name", "parent", "any"}:
            raise ValueError("A patch must contain name, parent and any")
        name, parent, choices = spec["name"], spec["parent"], spec["any"]
        if not isinstance(name, str) or not name or name != name.strip() or name in names or name == "*":
            raise ValueError(f"Invalid or duplicate class: {name}")
        if parent not in (*CLASSES, "*"):
            raise ValueError(f"Unknown base class: {parent}")
        if not isinstance(choices, list) or not choices or not all(isinstance(c, dict) and c for c in choices):
            raise ValueError("any must be a non-empty list of non-empty rules")
        patches.append((parent, Circuit([(name, bounds) for bounds in choices])))
        names.add(name)
    return patches


def load_patches(paths):
    def unique_fields(items):
        fields = dict(items)
        if len(fields) != len(items):
            raise ValueError("Duplicate key in class rule")
        return fields

    return compile_patches(json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
                           for p in paths)


def predict(values, patches=()):
    base = BASE(values)
    for parent, circuit in patches:
        if parent in (base, "*"):
            matched = circuit(values)
            if matched is not None:
                return matched
    return base


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--patch", type=Path, action="append", default=[], help="JSON class rule (repeatable)")
    args = parser.parse_args(argv)
    try:
        patches = load_patches(args.patch)
        with Image.open(args.image) as image:
            values = measure(image)
        print(json.dumps({"base": BASE(values), "prediction": predict(values, patches),
                          "features": values}, indent=2, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
