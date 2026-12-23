import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from experiments import galaxy_circuit as galaxy
from experiments.circuit_compiler import (
    Extension,
    MissingMeasurement,
    classify,
    compile_rules,
    load_rules,
    main,
    measure_ring,
    measure_shoulder,
    records,
)

SEED = 20261223
RULES = Path("examples/galaxy")
RING = json.loads((RULES / "ring-candidate.json").read_text())
Y, X = np.mgrid[-48:48, -48:48] + 0.5


def picture(light, noise=0.0):
    light = light + noise * np.random.default_rng(SEED).standard_normal(light.shape)
    return Image.fromarray(
        (255 * np.clip(light, 0, 1)).round().astype("uint8")
    ).convert("RGB")


def blob(sigma, dx=0, dy=0):
    return np.exp(-0.5 * ((X - dx) ** 2 + (Y - dy) ** 2) / sigma**2)


def ring(radius=20, core=4, amplitude=0.45, ratio=1.0, turn=0.0, dx=0, dy=0, arc=360):
    x, y = X - dx, Y - dy
    c, s = np.cos(np.deg2rad(turn)), np.sin(np.deg2rad(turn))
    u, v = c * x + s * y, (c * y - s * x) / ratio
    band = amplitude * np.exp(-0.5 * ((np.hypot(u, v) - radius) / 2.5) ** 2)
    band = band * (np.degrees(np.arctan2(v, u)) % 360 <= arc)
    return np.maximum(band, blob(core, dx, dy) if core else 0)


def spiral(pitch):
    radius = np.hypot(X, Y)
    arms = np.cos(2 * np.arctan2(Y, X) + pitch * np.log(radius))
    return np.minimum(np.exp(-radius / 16) * (1 + 0.6 * arms * (radius > 5)), 1)


def detects(light, noise=0.0):
    """The ring circuit alone, before the parent filter."""
    values, _ = measure_ring(picture(light, noise))
    return values is not None and Extension(RING)(values)


class CircuitCompilerTest(unittest.TestCase):
    def test_closed_rings_pass_the_circuit(self):
        for name, light, noise in [
            ("plain", ring(), 0),
            ("no core", ring(core=0), 0),
            ("small", ring(radius=13, core=3), 0),
            ("large", ring(radius=26), 0),
            ("shifted", ring(dx=4, dy=-3), 0),
            ("noisy", ring(), 0.03),
            ("inclined", ring(ratio=0.7), 0),
            ("inclined and turned", ring(ratio=0.7, turn=35), 0),
            ("faint", ring(amplitude=0.2), 0),
        ]:
            with self.subTest(name):
                self.assertTrue(detects(light, noise))

    def test_a_band_darker_than_the_sky_does_not_reject_a_ring(self):
        radius = np.hypot(X, Y)
        for key, dark in (
            ("ring_inner_contrast", radius < 18),
            ("ring_outer_contrast", (radius > 22) & (radius < 32)),
        ):
            light = np.where(
                (radius >= 18) & (radius <= 22), 0.5, np.where(dark, 0, 0.1)
            )
            with self.subTest(key):
                values, _ = measure_ring(picture(light))
                self.assertEqual(values[key], 1)
                self.assertTrue(detects(light))

    def test_lookalikes_fail_the_circuit_itself(self):
        disk = 0.8 * (np.hypot(X, Y) < 20)
        for name, light, noise in [
            ("solid disk", disk, 0),
            ("noisy disk", disk, 0.03),
            ("star", blob(2), 0),
            ("smooth galaxy", blob(9), 0),
            ("blank", 0 * X, 0),
            ("noise only", 0 * X + 0.05, 0.03),
            ("short arc", ring(arc=90), 0),
            ("half ring", ring(arc=180), 0),
            ("open spiral", spiral(5), 0),
            ("pair", np.maximum(blob(4, -12), blob(4, 12)), 0),
        ]:
            with self.subTest(name):
                self.assertFalse(detects(light, noise))

    def test_shoulder_needs_a_dip_then_a_ridge_on_fading_light(self):
        rule = Extension(json.loads((RULES / "ring-shoulder.json").read_text()))
        radius = np.hypot(X, Y)
        disk = 0.9 * np.exp(-radius / 12)

        def matches(light, noise=0.0):
            values, _ = measure_shoulder(picture(light, noise))
            return values is not None and rule(values)

        def on_disk(**options):
            band = ring(core=0, **options)
            return disk + band

        for name, light, noise in [
            ("shoulder", on_disk(radius=20, amplitude=0.12), 0),
            ("noisy", on_disk(radius=20, amplitude=0.12), 0.02),
            ("detached", ring(), 0),
            (
                "neighbour",
                np.maximum(on_disk(radius=20, amplitude=0.12), 0.8 * blob(2, 36, 10)),
                0,
            ),
        ]:
            with self.subTest(name):
                self.assertTrue(matches(light, noise))
        # The first ring rule demands a band brighter than its inside, so it misses this shoulder.
        self.assertFalse(detects(on_disk(radius=20, amplitude=0.05)))
        for name, light, noise in [
            ("exponential", disk, 0),
            ("noisy exponential", disk, 0.02),
            ("gaussian", blob(9), 0),
            ("bulge", np.exp(-3 * ((radius + 1) / 4) ** 0.25 + 2), 0),
            ("truncated", 0.8 * (radius < 20), 0),
            ("arc", on_disk(radius=20, amplitude=0.12, arc=150), 0),
            ("blank", 0 * X, 0),
        ]:
            with self.subTest(name):
                self.assertFalse(matches(light, noise))

    def test_each_rule_reports_its_own_missing_measurement(self):
        rules = load_rules(
            [RULES / "ring-candidate.json", RULES / "ring-shoulder.json"]
        )
        result = classify(picture(0 * X), rules)
        self.assertEqual(
            [r["skipped"] for r in result["rules"]],
            ["no signal above the sky", "no central signal above the sky"],
        )

    def test_missing_signal_is_skipped_with_a_reason(self):
        for light in (0 * X, blob(1.5)):
            values, reason = measure_ring(picture(light))
            self.assertIsNone(values)
            self.assertTrue(reason)
        result = classify(picture(0 * X), compile_rules([RING | {"parent": "*"}]))
        self.assertEqual(result["prediction"], "problem")
        self.assertIn("no signal", result["rules"][0]["skipped"])

    def test_parent_filter_is_reported_apart_from_the_measurement(self):
        rules = compile_rules([RING])
        result = classify(picture(ring()), rules)
        self.assertEqual(
            (result["base"], result["before"], result["prediction"]),
            ("round", "round", "ring-candidate"),
        )
        hollow = classify(picture(ring(core=0)), rules)
        self.assertEqual((hollow["base"], hollow["prediction"]), ("problem", "problem"))
        self.assertTrue(hollow["rules"][0]["circuit_matches"])
        self.assertFalse(hollow["rules"][0]["parent_matches"])

    def test_matrices_equal_direct_range_checks_at_the_bounds(self):
        spec = {
            "name": "x",
            "parent": "*",
            "any": [
                {"ring_coverage": [0.1, 0.3], "peak": [0.2, 0.7]},
                {"ring_inner_contrast": [-0.3, 1 / 3]},
            ],
        }
        circuit = Extension(spec)
        rng = np.random.default_rng(SEED)
        limits = {
            "ring_coverage": (0.1, 0.3),
            "peak": (0.2, 0.7),
            "ring_inner_contrast": (-0.3, 1 / 3),
        }
        points = {
            k: [
                f(v)
                for v in pair
                for f in (
                    lambda v: v,
                    lambda v: np.nextafter(v, -9),
                    lambda v: np.nextafter(v, 9),
                )
            ]
            + [-1.0, 0.25, 2.0]
            for k, pair in limits.items()
        }
        for _ in range(3000):
            values = {k: float(rng.choice(v)) for k, v in points.items()}
            direct = any(
                all(a <= values[k] <= b for k, (a, b) in bounds.items())
                for bounds in spec["any"]
            )
            self.assertEqual(circuit(values), direct, values)

    def test_equivalent_specs_compile_to_the_same_hash(self):
        bounds = RING["any"][0]
        same = RING | {
            "any": [{k: [float(v) for v in bounds[k]] for k in reversed(bounds)}]
        }
        self.assertEqual(Extension(RING).record(), Extension(same).record())
        self.assertEqual(Extension(RING).fingerprint(), Extension(same).fingerprint())
        self.assertNotEqual(
            Extension(RING).fingerprint(),
            Extension(RING | {"parent": "*"}).fingerprint(),
        )
        zero = [
            Extension(
                {"name": "x", "parent": "*", "any": [{"ring_coverage": [v, 1]}]}
            ).fingerprint()
            for v in (0, 0.0, -0.0)
        ]
        self.assertEqual(len(set(zero)), 1)

    def test_original_rules_keep_their_matrices_and_win_in_any_order(self):
        paths = [RULES / f"{name}.json" for name in ("barred-spiral", "star")]
        original, extended = load_rules([RULES / "ring-candidate.json", *paths])
        self.assertEqual(
            [c.fingerprint() for _, (_, c) in original],
            [c.fingerprint() for _, c in galaxy.load_patches(paths)],
        )
        self.assertEqual(
            galaxy.BASE.fingerprint(),
            "fc703566e575fa2b4c67a840dc6ea5668a4b0c271e8f8302b9f0d1d02109fefa",
        )
        nearly = {
            "name": "nearly-circular",
            "parent": "round",
            "any": [{"axis_ratio": [0.95, 1], "asymmetry": [0, 0.15]}],
        }
        for specs in ([RING, nearly], [nearly, RING]):
            result = classify(picture(ring()), compile_rules(specs))
            self.assertEqual(
                (result["before"], result["prediction"]),
                ("nearly-circular", "nearly-circular"),
            )

    def test_first_extension_wins_and_removal_restores_the_result(self):
        image, second = picture(ring()), RING | {"name": "second", "parent": "*"}
        self.assertEqual(
            classify(image, compile_rules([RING, second]))["prediction"],
            "ring-candidate",
        )
        self.assertEqual(
            classify(image, compile_rules([second, RING]))["prediction"], "second"
        )
        self.assertEqual(
            classify(image)["prediction"], galaxy.predict(galaxy.measure(image))
        )

    def test_bad_specs_are_rejected(self):
        def ranges(limits):
            return {"any": [{"ring_coverage": limits}]}

        for override in (
            ranges([1, 0]),
            ranges([0, float("nan")]),
            ranges([0, float("inf")]),
            ranges([True, 1]),
            ranges([0]),
            ranges("ab"),
            {"any": []},
            {"any": [{}]},
            {"any": [3]},
            {"any": None},
            {"parent": "disk"},
            {"parent": []},
            {"name": "round"},
            {"name": " x"},
            {"code": "1"},
            {"any": [{"ring_coverage": [0, 1]}, {}]},
        ):
            with self.subTest(override), self.assertRaises(ValueError):
                compile_rules([RING | override])
        original = {"name": RING["name"], "parent": "round", "any": [{"peak": [0, 1]}]}
        for specs in ([RING, RING], [original, RING], [RING, original], [None], [{}]):
            with self.assertRaises(ValueError):
                compile_rules(specs)
        with self.assertRaises(MissingMeasurement) as caught:
            compile_rules([RING | {"any": [{"__import__('os')": [0, 1]}]}])
        self.assertEqual(caught.exception.names, ["__import__('os')"])

    def test_command_explains_and_names_missing_measurements(self):
        def run(*args):
            with (
                contextlib.redirect_stdout(io.StringIO()) as out,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                code = main([str(a) for a in args])
            return code, json.loads(out.getvalue())

        with tempfile.TemporaryDirectory() as root:
            image, patch = Path(root) / "cutout.jpg", Path(root) / "rule.json"
            picture(ring(), 0.02).save(image)
            code, result = run(
                image, "--patch", RULES / "ring-candidate.json", "--explain"
            )
            self.assertEqual((code, result["prediction"]), (0, "ring-candidate"))
            self.assertEqual(
                result["compiled"]["rules"][0]["sha256"], Extension(RING).fingerprint()
            )
            patch.write_text(json.dumps(RING | {"any": [{"tail_length": [0, 1]}]}))
            self.assertEqual(
                run(image, "--patch", patch),
                (2, {"status": "needs_measurement", "missing": ["tail_length"]}),
            )
            patch.write_text(
                '{"name":"a","parent":"round","any":[{"ring_coverage":[0,1],"ring_coverage":[1,1]}]}'
            )
            with self.assertRaises(SystemExit):
                run(image, "--patch", patch)

    def test_records_are_reproducible(self):
        first, second = (
            json.dumps(records(load_rules(sorted(RULES.glob("*.json")))))
            for _ in range(2)
        )
        self.assertEqual(first, second)


if __name__ == "__main__":
    picture(ring(), 0.02).save(sys.argv[1], quality=95)
