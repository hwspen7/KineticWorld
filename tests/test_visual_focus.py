"""Coverage, timing, projection and gallery regression checks."""

import json
import tempfile
import shutil
import types
import unittest
from pathlib import Path
import numpy as np
from kineticworld.export import results
from kineticworld.export.visual_focus import (
    detail_views,
    detail_tour,
    footprint_focus,
    focused_intrinsics,
    focus_plan,
    historical_indices,
    neutral_focus,
)


class VisualFocusTests(unittest.TestCase):
    def test_reference_regions_all_visited_even_with_sparse_far_branches(self):
        depth = np.full((240, 426), np.inf)
        depth[110:139, 62:386] = 15.0
        depth[36:213, 204:237] = 18.0
        depth[2:7, 0:7] = 100.0
        depth[235:239, 421:426] = 120.0
        views, audit = detail_views(depth)
        self.assertGreater(len(views), 2)
        self.assertEqual(audit["reference_visible_pixel_fraction_visited"], 1.0)
        self.assertGreater(audit["max_detail_zoom"], 2.0)
        ys, xs = np.nonzero(np.isfinite(depth))
        covered = np.zeros(len(xs), bool)
        for v in views:
            cx, cy = v["center"]
            half = 0.5 / v["zoom"]
            covered |= (abs((xs + 0.5) / 426 - cx) <= half + 1e-9) & (
                abs((ys + 0.5) / 240 - cy) <= half + 1e-9
            )
        self.assertTrue(covered.all())

    def test_tour_starts_and_ends_wide_and_does_not_jump(self):
        depth = np.full((180, 320), np.inf)
        depth[80:100, 25:280] = 10.0
        depth[25:150, 150:170] = 10.0
        tour, audit = detail_tour(depth, 20, minimum_seconds=24.0)
        self.assertGreaterEqual(len(tour) / 20, 23.9)
        self.assertEqual(tour[0], ("overview", neutral_focus()))
        self.assertEqual(tour[-1], ("overview", neutral_focus()))
        self.assertIn("detail", [phase for phase, _ in tour])
        zooms = np.log([v["zoom"] for _, v in tour])
        centers = np.array([v["center"] for _, v in tour])
        self.assertLess(np.max(abs(np.diff(zooms))), 0.12)
        self.assertLess(np.max(np.linalg.norm(np.diff(centers, axis=0), axis=1)), 0.06)
        self.assertEqual(audit["reference_visible_pixel_fraction_visited"], 1.0)

    def test_tiny_map_gets_optical_magnification(self):
        d = np.full((180, 320), np.inf)
        d[70:108, 130:185] = 14.0
        p = footprint_focus(d)
        self.assertGreater(p["zoom"], 3.0)
        k = focused_intrinsics(3840, 2160, p)
        base = focused_intrinsics(3840, 2160, neutral_focus())
        self.assertAlmostEqual(k[0, 0] / base[0, 0], p["zoom"])
        for x, y in [(130 / 320, 70 / 180), (185 / 320, 108 / 180)]:
            sx = 0.5 + p["zoom"] * (x - p["center"][0])
            sy = 0.5 + p["zoom"] * (y - p["center"][1])
            self.assertTrue(0 <= sx <= 1 and 0 <= sy <= 1)
        self.assertEqual(k.shape, (3, 3))

    def test_history_preserves_all_ticks_and_slows_without_reordering(self):
        ids = historical_indices(299, 20, minimum_seconds=22.0)
        self.assertEqual(len(ids), 440)
        self.assertEqual(list(dict.fromkeys(ids)), list(range(299)))
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(historical_indices(1000, 20), list(range(1000)))

    def test_focus_probe_checkpoint_and_smooth_zoom(self):
        def probe(i):
            d = np.full((120, 200), np.inf)
            n = 10 if i < 42 else 50
            d[60 - n // 2 : 60 + n // 2, 100 - n : 100 + n] = 12.0
            return d

        p, s = focus_plan(100, 20, probe, extra_indices=[42])
        self.assertIn(42, [a["frame"] for a in s])
        self.assertEqual(len(p), 100)
        self.assertLessEqual(
            float(np.max(abs(np.diff(np.log([a["zoom"] for a in p]))))), 0.65 / 20 + 1e-9
        )
        self.assertTrue(all(1 <= a["zoom"] <= 8.000001 for a in p))

    def test_gallery_uses_clean_labels_and_no_resolution_text(self):
        from html.parser import HTMLParser

        class Links(HTMLParser):
            def __init__(self):
                super().__init__()
                self.explore = []

            def handle_starttag(self, tag, attrs):
                a = dict(attrs)
                if tag == "a" and a.get("class") == "live":
                    self.explore.append(a["href"])

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            assets = {
                name: {"file": name + ".mp4", "kind": "video", "width": 3840, "height": 2160}
                for name in results.LABELS
            }
            for scene in ("scene_01", "scene_04", "scene_07"):
                f = out / scene
                (f / "world" / "ticks").mkdir(parents=True)
                (f / "export_manifest.json").write_text(
                    json.dumps(dict(name=scene, schema=1, status="complete", assets=assets))
                )
            page = results.preview(out).read_text(encoding="utf-8")
            self.assertIn("<h1>KineticWorld</h1>", page)
            for word in ("Drive", "Atlas", "Dynamics", "Evolution"):
                self.assertIn(">" + word + "</a>", page)
            self.assertNotIn("Reconstruction results", page)
            self.assertNotIn("3840", page)
            self.assertNotIn("2160", page)
            parser = Links()
            parser.feed(page)
            self.assertEqual(
                set(parser.explore),
                {
                    f"http://127.0.0.1:8767/view?scene={scene}&mode={mode}"
                    for scene in ("scene_01", "scene_04", "scene_07")
                    for mode in ("rgb", "atlas", "layers", "replay")
                },
            )
            self.assertEqual(len(parser.explore), 12)
            (out / "scene_01" / "world" / "ticks").rmdir()
            parser = Links()
            parser.feed(results.preview(out).read_text(encoding="utf-8"))
            self.assertEqual(len(parser.explore), 8)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_extended_videos_keep_every_recorded_tick_and_final_tour_is_historical(self):
        from kineticworld.export import scene_renderer as engine

        xyz = np.array([[1, 0, 0], [2, 1, 1], [3, 0, 0]], np.float32)
        cloud = engine.Cloud(
            xyz,
            np.array([[200, 50, 0], [20, 200, 20], [40, 70, 200]], np.uint8),
            np.ones(3, np.float32),
        )

        class World:
            def __init__(self, path):
                self.snapshot_ids = [0, 12, 24]
                self.valid_ticks = []
                for i in range(36):
                    pose = np.eye(4)
                    pose[0, 3] = i / 10
                    self.valid_ticks.append(
                        types.SimpleNamespace(idx=i, ns=i * 100_000_000, pose=pose)
                    )
                self.route = np.array([t.pose[:3, 3] for t in self.valid_ticks])

            def final(self):
                return cloud

            def static_at(self, tick):
                return cloud, (tick.idx // 12) * 12

            def movers(self, i):
                return cloud

        class Renderer:
            def __init__(self, backend):
                self.cache = []

            def render(self, parts, T, w, h, K=None, diagnostic=False):
                self.assertions = (len(parts), K.shape)
                depth = np.full((h, w), np.inf, np.float32)
                depth[h // 3 : 2 * h // 3, w // 4 : 3 * w // 4] = 12.0
                rgb = np.zeros((h, w, 3), np.uint8)
                rgb[depth < np.inf] = (55, 155, 235)
                return rgb, depth

        module = types.SimpleNamespace(
            World=World,
            Cloud=engine.Cloud,
            Renderer=Renderer,
            Video=engine.Video,
            look_at=engine.look_at,
        )
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            assets = results.derive(out, out, 640, 0, 5.0, module, modes=results.REFRAME_MODES)
            for mode in results.REFRAME_MODES:
                a = assets[mode]
                self.assertEqual(a["detail_tour"]["reference_visible_pixel_fraction_visited"], 1.0)
                self.assertEqual((a["width"], a["height"]), (640, 360))
                self.assertGreaterEqual(a["duration_s"], 29.0)
            rows = json.loads((out / "4D_Reconstruction_frames.json").read_text())
            history = [r for r in rows if r["phase"] == "history"]
            tour = [r for r in rows if r["phase"] != "history"]
            self.assertEqual(list(dict.fromkeys(r["tick"] for r in history)), list(range(36)))
            self.assertTrue(all(r["checkpoint"] <= r["tick"] for r in rows))
            self.assertTrue(all(r["tick"] == 35 and r["checkpoint"] == 24 for r in tour))
            self.assertTrue(all(not r["overview_inset"] for r in rows if r["phase"] == "detail"))
            self.assertEqual(assets["4D_Reconstruction"]["frames"], len(rows))


if __name__ == "__main__":
    unittest.main()
