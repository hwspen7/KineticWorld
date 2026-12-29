"""Regression checks for the installed package, CLI identities and checkout paths."""

from pathlib import Path
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import kineticworld
from kineticworld.__main__ import COMMANDS, EVALUATION, TRAINING
from kineticworld.paths import project_root


ROOT = Path(__file__).resolve().parents[1]


class PackageIdentityTests(unittest.TestCase):
    def test_project_metadata_and_package_directory(self):
        metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(metadata["project"]["name"], "kineticworld")
        self.assertEqual(metadata["project"]["scripts"], {"kineticworld": "kineticworld.__main__:main"})
        self.assertEqual(metadata["tool"]["setuptools"]["packages"]["find"]["include"], ["kineticworld*"])
        self.assertEqual(Path(kineticworld.__file__).resolve().parent, ROOT / "src" / "kineticworld")

    def test_all_registered_entrypoints_exist(self):
        package = ROOT / "src" / "kineticworld"
        modules = [entry[0] for entry in COMMANDS.values() if entry[0] not in ("evaluation", "training")]
        modules.extend(f"evaluation.{module}" for module in EVALUATION.values())
        modules.extend(f"training.{module}" for module in TRAINING.values())
        for module in modules:
            with self.subTest(module=module):
                self.assertTrue(package.joinpath(*module.split(".")).with_suffix(".py").is_file())

    def test_capture_configs_exist(self):
        for suffix in ("av2", "av2_16g", "av2_light", "pandaset", "pandaset_raw"):
            with self.subTest(config=suffix):
                self.assertTrue((ROOT / "configs" / f"kineticworld_{suffix}.yaml").is_file())

    def test_checkout_root_override(self):
        with patch.dict(os.environ, {"KINETICWORLD_HOME": str(ROOT)}):
            self.assertEqual(project_root(), ROOT)
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"KINETICWORLD_HOME": directory}):
                with self.assertRaisesRegex(RuntimeError, "KINETICWORLD_HOME"):
                    project_root()

    def test_top_level_and_export_help(self):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        for args in (("--help",), ("export", "--help"), ("evaluate", "--help"), ("train", "--help")):
            with self.subTest(args=args):
                result = subprocess.run(
                    [sys.executable, "-m", "kineticworld", *args],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=30,
                )
                self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
