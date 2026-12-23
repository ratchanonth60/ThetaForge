import json
import tempfile
import unittest
from pathlib import Path

from experiments.rule_compiler import load_domain, number
from experiments.sdss_rules import BRIGHT, DOMAIN, bright, measurements, summarise


def predict(kind="6", errors="0.02", **mags):
    row = {f"{k}pmag": str(mags.get(k, "")) for k in "ugriz"} | {"class": kind}
    row |= {f"e_{k}pmag": errors for k in "ugi"}
    return load_domain(DOMAIN).predict({k: number(str(v)) for k, v in measurements(row).items()})["prediction"]


class SdssRulesTest(unittest.TestCase):
    def test_published_cuts(self):
        for want, mags in [
            ("QSO", dict(u=19.2, g=19, r=18.9, i=18.8, z=18.7)),  # UV excess
            ("STAR", dict(u=19, g=19, r=19.3, i=19.6, z=19.9)),  # white dwarf box
            ("STAR", dict(u=20.1, g=19, r=19.2, i=19.3, z=19.4)),  # A star box
            ("STAR", dict(u=19.3, g=19, r=18.6, i=17.6, z=17)),  # white dwarf + M dwarf box
            ("QSO", dict(u=24, g=20.5, r=19, i=18.9, z=18.8)),  # gri region
            ("QSO", dict(u=25, g=23, r=21, i=19.5, z=19.4)),  # riz region
            ("QSO", dict(u=22.5, g=20, r=19.7, i=19.6, z=19.5)),  # ugr region
            ("STAR", dict(u=19, g=17.5, r=17, i=16.8, z=16.7)),  # ordinary star
        ]:
            with self.subTest(mags):
                self.assertEqual(predict(**mags), want)
        blue = dict(u=19.2, g=19, r=18.9, i=18.8, z=18.7)
        self.assertEqual(predict("3", **blue), "GALAXY")
        self.assertEqual(predict(errors="0.15", **blue), "STAR")

    def test_missing_magnitude_is_unanswered(self):
        self.assertIsNone(predict(u="", g=19, r=19, i=19, z=19))

    def test_summary_counts_unanswered_as_wrong(self):
        report = summarise(["QSO", "QSO", "STAR"], ["QSO", None, "QSO"])
        self.assertEqual((report["accuracy"]["k"], report["unanswered"]), (1, 1))
        self.assertEqual((report["recall"]["QSO"]["rate"], report["precision"]["QSO"]["rate"]), (0.5, 0.5))
        self.assertIsNone(report["precision"]["GALAXY"])

    def test_bright_rules_only_add_the_magnitude_limits(self):
        full, limited = (json.loads(p.read_text())["rules"] for p in (DOMAIN, BRIGHT))
        self.assertEqual([r | {"when": {"i": [15, 19.1]} | r["when"]} for r in full], limited)

    def test_bright_holdout_needs_its_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "holdout.csv").write_text("x")
            (root / "bright.lock").write_text("")
            with self.assertRaisesRegex(ValueError, "Not locked"):
                bright(root, "holdout")
            self.assertFalse((root / "bright-holdout.csv").exists())
            (root / "bright-holdout.json").write_text("{}")
            with self.assertRaisesRegex(FileExistsError, "Already scored"):
                bright(root, "holdout")
