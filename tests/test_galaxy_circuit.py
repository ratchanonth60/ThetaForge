import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.galaxy_circuit import BASE, compile_patches, measure, predict


def ellipse(major, minor):
    y, x = np.mgrid[-48:48, -48:48] + 0.5
    light = 255 * np.exp(-0.5 * ((x / major) ** 2 + (y / minor) ** 2))
    return Image.fromarray(light.round().astype("uint8")).convert("RGB")


class GalaxyCircuitTest(unittest.TestCase):
    def test_a_detached_source_is_not_a_merger(self):
        field = np.array(ellipse(5, 5))
        other = np.roll(np.asarray(ellipse(3, 3)), 28, axis=1)
        self.assertEqual(predict(measure(Image.fromarray(np.maximum(field, other)))), "round")

    def test_six_spikes_distinguish_a_star_from_a_single_streak(self):
        spec = json.loads(Path("examples/galaxy/star.json").read_text())
        patch = compile_patches([spec])
        y, x = np.mgrid[-48:48, -48:48] + 0.5
        field = np.array(ellipse(3, 3))
        for n in range(3):
            angle = 0.2 + n * np.pi / 3
            field[np.abs(x * np.sin(angle) - y * np.cos(angle)) < 1] = 155
            label = predict(measure(Image.fromarray(field)), patch)
            if n == 0:
                self.assertNotEqual(label, "star")
        self.assertEqual(label, "star")

    def test_geometry_and_empty_field(self):
        for image, expected in [(ellipse(10, 10), "round"), (ellipse(12, 8), "in-between"),
                                (ellipse(16, 3), "edge-on"), (Image.new("RGB", (96, 96)), "problem")]:
            for view in (image, image.rotate(90)):
                values = measure(view)
                self.assertTrue(np.isfinite(list(values.values())).all())
                self.assertEqual(predict(values), expected)

    def test_non_square_cutout_preserves_the_axis_ratio(self):
        field = Image.new("RGB", (192, 96))
        field.paste(ellipse(10, 10), (48, 0))
        self.assertEqual(predict(measure(field)), "round")

    def test_spiral_signal_survives_reflection_and_is_absent_on_ellipses(self):
        y, x = np.mgrid[-48:48, -48:48] + 0.5
        radius = np.hypot(x, y)
        arms = np.cos(2 * np.arctan2(y, x) + 5 * np.log(radius))
        disk = np.exp(-radius / 16) * (1 + 0.6 * arms * (radius > 5))
        image = Image.fromarray((255 * np.minimum(disk, 1)).astype("uint8"))
        for view in (image, image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)):
            values = measure(view)
            self.assertGreater(values["winding"], 0.1)
            self.assertEqual(predict(values), "spiral")
        self.assertLess(measure(ellipse(12, 8))["winding"], 0.01)

    def test_user_can_add_a_class_and_roll_back_without_data(self):
        before = BASE.fingerprint()
        values = measure(ellipse(10, 10))
        patch = {"name": "circular", "parent": "round", "any": [{"axis_ratio": [0.95, 1]}]}
        extra = compile_patches([patch])
        self.assertEqual(predict(values, extra), "circular")
        self.assertEqual(predict(values), "round")
        self.assertEqual(predict(dict(values, axis_ratio=0.9), extra), "round")
        self.assertEqual(predict(dict(values, axis_ratio=0.95), extra), "circular")
        self.assertEqual(predict(measure(ellipse(12, 8)), extra), "in-between")
        self.assertEqual(BASE.fingerprint(), before)

    def test_overlapping_additions_respect_scope_and_command_order(self):
        values = measure(ellipse(10, 10))
        any_bright = {"name": "bright", "parent": "*", "any": [{"peak": [0.8, 1]}]}
        round_only = {"name": "disk", "parent": "round", "any": [{"peak": [0.8, 1]}]}
        first = compile_patches([round_only, any_bright])
        self.assertEqual(predict(values, first), "disk")
        self.assertEqual(predict(values, first[::-1]), "bright")
        self.assertEqual(predict(measure(ellipse(12, 8)), first), "bright")
        self.assertEqual(predict(measure(ellipse(12, 8)), first[:1]), "in-between")

    def test_bar_needs_stable_inner_direction_and_a_twisted_outer_disk(self):
        patch = compile_patches([json.loads(Path("examples/galaxy/barred-spiral.json").read_text())])
        values = dict(measure(ellipse(10, 10)), texture=0.3, axis_ratio=0.75, inner_ellipticity=0.5,
                      ellipticity_drop=0.2, twist_deg=25, inner_twist_deg=5)
        self.assertEqual(predict(values), "spiral")
        self.assertEqual(predict(values, patch), "barred-spiral")
        self.assertEqual(predict(dict(values, inner_twist_deg=45), patch), "spiral")
        self.assertEqual(predict(dict(values, twist_deg=0), patch), "spiral")

    def test_bad_rules_cannot_silently_match(self):
        good = {"name": "custom", "parent": "round", "any": [{"peak": [0, 1]}]}
        for override in ({"parent": "unknown"}, {"name": "round"}, {"typo": 1},
                         {"any": []}, {"any": [{}]}, {"any": [{"unknown": [0, 1]}]},
                         {"any": [{"peak": [0, 10**400]}]}, {"any": [{"peak": [False, 1]}]},
                         {"any": [{"peak": [1, 0]}]}, {"any": [{"peak": [0, float("nan")]}]}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                compile_patches([good | override])
        with self.assertRaises(ValueError):
            compile_patches([good, good])

    def test_command_on_an_unseen_file(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test.png"
            ellipse(10, 10).save(path)
            patch = Path(root) / "new.json"
            patch.write_text(json.dumps({"name": "bright", "parent": "round", "any": [{"peak": [0.8, 1]}]}))
            result = subprocess.check_output([sys.executable, "-m", "experiments.galaxy_circuit",
                                              str(path), "--patch", str(patch)])
            record = json.loads(result)
            self.assertEqual((record["base"], record["prediction"]), ("round", "bright"))
            self.assertGreater(record["features"]["peak"], 0.8)
            patch.write_text('{"name":"bright","parent":"round","any":[{"peak":[0,0.1],"peak":[0.8,1]}]}')
            result = subprocess.run([sys.executable, "-m", "experiments.galaxy_circuit", str(path),
                                     "--patch", str(patch)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Duplicate", result.stderr)
