import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from experiments import galaxy_circuit as galaxy
from experiments.rule_compiler import Domain, MissingMeasurement, load_domain, load_json, main, read_rows, score

DOMAINS, GALAXY = Path("examples/domains"), Path("examples/galaxy")
SPEC = {"name": "toy", "source": "csv", "features": {"a": "unit", "b": "unit"}, "classes": ["low", "rest"],
        "rules": [{"class": "low", "when": {"a": [0, 0.3]}}, {"class": "rest", "when": {}}]}
PATCH = {"name": "x", "parent": "low", "any": [{"b": [1, 2]}]}


class RuleCompilerTest(unittest.TestCase):
    def test_galaxy_domain_compiles_to_the_original_matrices(self):
        paths = [GALAXY / "barred-spiral.json", GALAXY / "star.json"]
        domain = load_domain(DOMAINS / "galaxy.json", paths)
        self.assertEqual(domain.base.fingerprint(), galaxy.BASE.fingerprint())
        self.assertEqual([c.fingerprint() for *_, c in domain.patches],
                         [c.fingerprint() for _, c in galaxy.load_patches(paths)])

    def test_bounds_match_direct_checks(self):
        domain = Domain(SPEC, [PATCH])
        for a in (0, np.nextafter(0, -1), 0.3, np.nextafter(0.3, 1), -1e308, 1e308):
            for b in (1, np.nextafter(1, 0), 2, np.nextafter(2, 3)):
                base = "low" if 0 <= a <= 0.3 else "rest"
                want = "x" if base == "low" and 1 <= b <= 2 else base
                got = domain.predict({"a": float(a), "b": float(b)})
                self.assertEqual((got["base"], got["prediction"]), (base, want))

    def test_missing_values_never_reach_the_catch_all(self):
        domain = Domain(SPEC, [PATCH])
        result = domain.predict({"a": None, "b": 1.})
        self.assertIsNone(result["prediction"])
        self.assertIn("a", result["reason"])
        result = domain.predict({"a": 0.1, "b": None})
        self.assertEqual(result["prediction"], "low")
        self.assertIn("x skipped", result["reason"])
        gap = Domain(SPEC | {"rules": SPEC["rules"][:1]}).predict({"a": 5., "b": 1.})
        self.assertEqual((gap["prediction"], gap["reason"]), (None, "no rule matched"))

    def test_first_patch_wins_and_removal_restores_the_base(self):
        other = PATCH | {"name": "y", "parent": "*"}
        row = {"a": 0.1, "b": 1.5}
        self.assertEqual(Domain(SPEC, [PATCH, other]).predict(row)["prediction"], "x")
        self.assertEqual(Domain(SPEC, [other, PATCH]).predict(row)["prediction"], "y")
        self.assertEqual(Domain(SPEC).predict(row)["prediction"], "low")

    def test_bad_specs_are_rejected(self):
        def rule(when):
            return {"rules": [{"class": "low", "when": when}]}

        for change in ({"source": "os"}, {"source": []}, {"features": {}}, {"features": {"a": ""}},
                       {"features": ["a"]}, {"classes": ["low", "low"]}, {"classes": ["*"]}, {"rules": []},
                       {"extra": 1}, rule({"a": [1, 0]}), rule({"a": [0, float("nan")]}), rule({"a": [False, 1]}),
                       rule({"a": [0, 10**400]}), rule(None), {"rules": [{"class": "no", "when": {}}]}):
            with self.subTest(change), self.assertRaises(ValueError):
                Domain(SPEC | change)
        for change in ({"parent": "no"}, {"parent": []}, {"name": "low"}, {"any": []}, {"any": [{}]}, {"any": [1]},
                       {"code": 1}):
            with self.subTest(change), self.assertRaises(ValueError):
                Domain(SPEC, [PATCH | change])
        with self.assertRaises(ValueError):
            Domain(SPEC, [PATCH, PATCH])
        with self.assertRaises(MissingMeasurement):
            Domain(SPEC, [PATCH | {"any": [{"c": [0, 1]}]}])
        with self.assertRaises(MissingMeasurement):
            Domain(SPEC | {"source": "basic-image"})

    def test_csv_uses_declared_columns_only(self):
        domain = Domain(SPEC)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.csv"
            path.write_text("id,b,a,label\n7,1,0.2,low\n8,nan,,rest\n")
            rows = list(read_rows(domain, path, "label"))
            self.assertEqual(rows, [(2, {"a": 0.2, "b": 1.}, "low"), (3, {"a": None, "b": None}, "rest")])
            with self.assertRaisesRegex(ValueError, "also a measurement"):
                list(read_rows(domain, path, "a"))
            for text in ("a,a\n1,2\n", "a\n1\n", "", "a,b\n1\n"):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    list(read_rows(domain, path))
            path.write_text('{"a": 1, "a": 2}')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_json(path)
        self.assertEqual(score([("low", "low"), ("low", None), ("rest", "low")])["correct"], 1)

    def test_commands_on_a_table_and_an_image(self):
        def run(*args):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = main([str(a) for a in args])
            return code, [json.loads(line) for line in out.getvalue().splitlines()]

        code, lines = run(DOMAINS / "cyclone.json", DOMAINS / "cyclone.csv", "--patch",
                          DOMAINS / "super-typhoon.json", "--score", "expected")
        self.assertEqual(code, 0)
        self.assertEqual([r["prediction"] for r in lines[:-1]],
                         ["depression", "category-1", "category-3", "super-typhoon", "super-typhoon", None])
        total = lines[-1]["score"]
        self.assertEqual((total["n"], total["correct"], total["unlabelled"]), (5, 5, 1))
        with tempfile.TemporaryDirectory() as folder:
            path, patch = Path(folder) / "blue.png", Path(folder) / "p.json"
            Image.new("RGB", (50, 40), (90, 140, 220)).save(path)
            code, lines = run(DOMAINS / "cifar10.json", path, "--explain")
            self.assertEqual((code, lines[1]["prediction"]), (0, "airplane"))
            patch.write_text(json.dumps({"name": "n", "parent": "cat", "any": [{"whiskers": [1, 9]}]}))
            self.assertEqual(run(DOMAINS / "cifar10.json", path, "--patch", patch),
                             (2, [{"status": "needs_measurement", "missing": ["whiskers"]}]))

    def test_tables_need_neither_galaxy_code_nor_pillow(self):
        code = ("import sys; from experiments.rule_compiler import load_domain; "
                "load_domain('examples/domains/cyclone.json'); "
                "sys.exit(any(m in sys.modules for m in ('PIL', 'torch', 'experiments.galaxy_circuit')))")
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)
