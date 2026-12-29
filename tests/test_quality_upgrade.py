"""Dependency-free unit tests for the new diagnostic contracts and recorder branches.

AST extraction permits branch tests even on packaging machines without PyTorch/OpenCV.
These are not substitutes for the existing runtime/CUDA or real AV2 tests.
"""

import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from reality_view.evaluation.focused_evidence import atomic_json
from reality_view.evaluation.focused_evidence import append_post_session
from reality_view.evaluation.focused_evidence import fingerprint
from reality_view.evaluation.focused_evidence import same_samples
from reality_view.evaluation.focused_evidence import strict_rss_series

ROOT = Path(__file__).resolve().parents[1]


def recorder_method(name):
    tree = ast.parse(
        (ROOT / "src/reality_view/runtime/pipeline/recorder.py").read_text(encoding="utf-8")
    )
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FrameRecorder")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    future = ast.parse("from __future__ import annotations").body[0]
    module = ast.fix_missing_locations(ast.Module(body=[future, fn], type_ignores=[]))
    names = {}
    exec(
        compile(module, str(ROOT / "src/reality_view/runtime/pipeline/recorder.py"), "exec"), names
    )
    return names[name]


class P11_1UnitTests(unittest.TestCase):
    def test_headless_no_output_skips_composition(self):
        def fail(*args):
            raise AssertionError("engine-only submitted unused canvas")

        obj = SimpleNamespace(
            _pending_encode_exc=None,
            headless=True,
            writer=None,
            composing=None,
            recording_failed=False,
            display_worker=SimpleNamespace(submit=fail),
        )
        self.assertTrue(recorder_method("step")(obj, None, None, {}, 0, None))

    def test_injected_writer_retains_submission(self):
        marker = object()
        obj = SimpleNamespace(
            _pending_encode_exc=None,
            headless=True,
            writer=object(),
            composing=None,
            recording_failed=False,
            _compose_and_write=lambda *a: None,
            display_worker=SimpleNamespace(submit=lambda *a: marker),
        )
        self.assertTrue(recorder_method("step")(obj, None, None, {}, 0, None))
        self.assertIs(obj.composing, marker)

    def test_pending_encode_error_not_swallowed(self):
        obj = SimpleNamespace(_pending_encode_exc=ValueError("failed"))
        with self.assertRaisesRegex(RuntimeError, "video encode failure"):
            recorder_method("step")(obj, None, None, {}, 0, None)
        self.assertIsNone(obj._pending_encode_exc)

    def test_close_drains_before_releasing_buffers(self):
        events = []

        def result(**kwargs):
            events.append("drain")

        def shutdown(**kwargs):
            events.append("shutdown")

        obj = SimpleNamespace(
            _closed=False,
            composing=SimpleNamespace(result=result),
            encoding=SimpleNamespace(result=result),
            _canvas_pair=(object(),),
            _io_timeout_s=1,
            display_worker=SimpleNamespace(shutdown=shutdown),
            encode_worker=SimpleNamespace(shutdown=shutdown),
            writer=None,
            headless=True,
        )
        close = recorder_method("close")
        close(obj)
        close(obj)
        self.assertEqual(events, ["drain", "drain", "shutdown", "shutdown"])
        self.assertEqual(obj._canvas_pair, ())
        self.assertIsNone(obj.composing)
        self.assertIsNone(obj.encoding)

    def test_close_keeps_buffers_on_timeout(self):
        def timeout(**kwargs):
            raise TimeoutError()

        obj = SimpleNamespace(
            _closed=False,
            composing=SimpleNamespace(result=timeout),
            encoding=None,
            _canvas_pair=(object(),),
            _io_timeout_s=1,
            display_worker=SimpleNamespace(shutdown=lambda **k: None),
            encode_worker=SimpleNamespace(shutdown=lambda **k: None),
            writer=None,
            headless=True,
            log=SimpleNamespace(warning=lambda *a: None),
        )
        recorder_method("close")(obj)
        self.assertTrue(obj._canvas_pair)
        self.assertIsNotNone(obj.composing)

    def test_rss_nonfinite_missing_and_rise(self):
        def records(v):
            return [{"rss_valid": True, "rss_after_gc_mib": x} for x in v]

        self.assertFalse(strict_rss_series([])["valid"])
        self.assertFalse(strict_rss_series(records([100, float("nan"), 110]))["valid"])
        self.assertFalse(strict_rss_series(records([100, True, 110]))["valid"])
        self.assertFalse(strict_rss_series([None, {}, {}])["valid"])
        self.assertFalse(strict_rss_series(records([100, 400, 101]))["within_256_mib_diagnostic"])
        self.assertTrue(strict_rss_series(records([100, 150, 110]))["within_256_mib_diagnostic"])

    def test_exact_heldout_pair_identity(self):
        a = [
            {
                "tick": 15,
                "ts_ns": 123456,
                "cam": "ring_front_left",
                "target_sha256": "a" * 64,
                "camera_geometry_sha256": "b" * 64,
                "shape": [720, 1280, 3],
            }
        ]
        self.assertTrue(same_samples(a, a))
        for key, value in [
            ("ts_ns", 123457),
            ("target_sha256", "c" * 64),
            ("camera_geometry_sha256", "d" * 64),
            ("shape", [721, 1280, 3]),
            ("cam", "ring_front_right"),
        ]:
            self.assertFalse(same_samples(a, [{**a[0], key: value}]))
        self.assertFalse(same_samples(a * 2, a * 2))
        self.assertFalse(same_samples(a, [None]))
        self.assertFalse(same_samples([], []))

    def test_atomic_sidecar_and_no_historical_rewrite(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            metrics = root / "metrics.json"
            metrics.write_bytes(b'{"original":true}')
            sidecar = root / "p11_1_post_session.json"
            append_post_session(sidecar, {"rss_valid": True, "rss_after_gc_mib": 100.0})
            self.assertEqual(metrics.read_bytes(), b'{"original":true}')
            self.assertEqual(json.loads(sidecar.read_text())["rss_after_gc_mib"], 100.0)
            with self.assertRaises(ValueError):
                atomic_json(sidecar, {"value": float("nan")})
            self.assertEqual(json.loads(sidecar.read_text())["rss_after_gc_mib"], 100.0)
            self.assertEqual(len(list(root.glob("*.tmp"))), 0)

    def test_fingerprint_matches_original_lf_contract(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "src").mkdir()
            path = root / "src/test.py"
            path.write_bytes(b"a = 1\r\n")
            expected = hashlib.sha256(b"src/test.py\x00a = 1\n\n").hexdigest()
            self.assertEqual(fingerprint(root), expected)
            path.write_bytes(b"a = 1\n")
            self.assertEqual(fingerprint(root), expected)


if __name__ == "__main__":
    unittest.main()
