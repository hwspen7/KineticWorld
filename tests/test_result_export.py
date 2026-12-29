"""Offline tests for the real output contract; CUDA rasterization is injected."""

from pathlib import Path
import shutil, subprocess, tempfile, types, unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from kineticworld.export import results as e
from kineticworld.export import scene_renderer as engine


class DummyRenderer:
    def __init__(self, backend):
        assert backend == "native"
        self.cache = []

    def render(self, parts, T, w, h, **opts):
        assert len(parts) > 0 and np.isfinite(T).all()
        rgb = np.zeros((h, w, 3), np.uint8)
        rgb[:, : w // 2] = [67, 105, 151]
        rgb[:, w // 2 :] = [175, 115, 62]
        return rgb, np.ones((h, w), np.float32)


def fixture(parent, name="arbitrary_drive"):
    root = Path(parent) / name
    run = root / "run"
    world = root / "world"
    for p in (run, world / "ticks", world / "static"):
        p.mkdir(parents=True)
    (run / "config.yaml").write_text("render_w: 1920\n")
    (run / "metrics.json").write_text("{}")
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=10",
            "-frames:v",
            "4",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-pix_fmt",
            "yuv420p",
            str(run / "demo.mp4"),
        ],
        check=True,
    )
    for i in range(4):
        xyz = np.array([[i, -1, 0], [i + 1, 1, 2], [i + 2, 2, 3]], np.float32)
        kw = dict(
            xyz=xyz,
            rgb=np.array([[20, 30, 40], [120, 130, 140], [240, 230, 220]], np.uint8),
            radius=np.ones(3, np.float32) * 0.15,
        )
        T = np.eye(4)
        T[0, 3] = i
        np.savez(
            world / "ticks" / f"{i:05d}.npz",
            **kw,
            T_we=T,
            tick_ts_ns=np.int64(1000000000 + i * 100000000),
        )
        if i in (0, 2):
            np.savez(world / "static" / f"{i:05d}.npz", **kw)
    np.savez(world / "world_map.npz", **kw)
    return e.Capture(name, run, world)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
class ExportTests(unittest.TestCase):
    def test_generic_batch_native_assets_resume_and_preview(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            c = fixture(base / "inputs")
            out = base / "results"
            out.mkdir()
            module = types.SimpleNamespace(
                **{k: getattr(engine, k) for k in ["World", "Cloud", "Video", "look_at", "chase"]},
                Renderer=DummyRenderer,
            )

            def derive(root, world, w, n, fps):
                return e.derive(root, world, w, n, fps, module)

            self.assertEqual([x.name for x in e.discover(base / "inputs")], ["arbitrary_drive"])
            original = e.sha(c.run / "demo.mp4")
            m = e.output_one(c, out, 640, 0, None, "auto", derived=derive)
            f = out / c.name
            self.assertEqual(set(m["assets"]), set(e.LABELS))
            self.assertEqual(e.sha(f / "Cinematic_World.mp4"), original)
            self.assertEqual(m["assets"]["Cinematic_World"]["width"], 320)
            self.assertEqual(m["assets"]["Dynamic_Layers"]["frames"], 4)
            self.assertEqual(m["assets"]["Spatial_Atlas"]["frames"], 4)
            self.assertEqual(m["assets"]["4D_Reconstruction"]["width"], 640)
            with Image.open(f / "Spatial_Atlas.png") as im:
                self.assertEqual(im.size, (640, 360))
            import json

            rows = json.loads((f / "4D_Reconstruction_frames.json").read_text())
            self.assertEqual([r["checkpoint"] for r in rows], [0, 0, 2, 2])
            self.assertEqual(e.sha(c.run / "demo.mp4"), original)
            index = e.preview(out).read_text()
            self.assertIn("arbitrary drive", index)
            self.assertIn("Cinematic_World.mp4", index)
            self.assertNotIn("<script", index)
            self.assertNotIn("/api/", index)
            with patch.object(
                e, "media_info", side_effect=AssertionError("must not render on resume")
            ):
                self.assertEqual(
                    e.output_one(c, out, 640, 0, None, "auto", derived=derive)["fingerprint"],
                    m["fingerprint"],
                )
            with self.assertRaises(RuntimeError):
                e.output_one(c, out, 1280, 0, None, "auto", derived=derive)
            (f / "Dynamic_Layers.png").write_bytes(b"tampered")
            with self.assertRaises(RuntimeError):
                e.output_one(c, out, 640, 0, None, "auto", derived=derive)

    def test_reframe_preserves_source_and_other_assets(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            c = fixture(base / "inputs")
            out = base / "results"
            out.mkdir()
            module = types.SimpleNamespace(
                **{k: getattr(engine, k) for k in ["World", "Cloud", "Video", "look_at", "chase"]},
                Renderer=DummyRenderer,
            )

            def derived(root, world, w, n, fps, **kw):
                return e.derive(root, world, w, n, fps, module, **kw)

            m = e.output_one(c, out, 640, 0, None, "auto", derived=derived)
            f = out / c.name
            before = {
                k: e.sha(f / k)
                for k in (
                    "Cinematic_World.mp4",
                    "Dynamic_Layers.mp4",
                    "world/world_map.npz",
                    "run/demo.mp4",
                )
            }
            m["assets"]["Spatial_Atlas"]["framing_revision"] = 3
            m["assets"]["4D_Reconstruction"]["framing_revision"] = 3
            e.dump(f / "export_manifest.json", m)
            m2 = e.reframe_one(f, derived=derived)
            self.assertEqual(m2["assets"]["Spatial_Atlas"]["kind"], "video")
            self.assertEqual(m2["assets"]["Spatial_Atlas"]["frames"], 4)
            self.assertEqual(
                m2["assets"]["Spatial_Atlas"]["camera_audit"]["minimum_support_inside_frame"], 1.0
            )
            self.assertEqual(
                m2["assets"]["4D_Reconstruction"]["camera_audit"]["minimum_support_inside_frame"],
                1.0,
            )
            import json

            rows = json.loads((f / "Spatial_Atlas_frames.json").read_text())
            self.assertEqual(len(rows), 4)
            self.assertGreater(len({r["camera"]["yaw"] for r in rows}), 1)
            self.assertEqual(len({r["static_points"] for r in rows}), 1)
            self.assertEqual(e.media_info(f / "Spatial_Atlas.mp4")["width"], 640)
            self.assertEqual(before, {k: e.sha(f / k) for k in before})
            self.assertEqual(m["fingerprint"], m2["fingerprint"])
            self.assertTrue(any(out.glob(".previous_framing_*")))
            self.assertEqual(m2["assets"]["Spatial_Atlas"]["framing_revision"], e.FRAMING_REVISION)
            self.assertNotIn("Interactive 3D", e.preview(out).read_text())
            self.assertIn("Spatial_Atlas.mp4", e.preview(out).read_text())
            with patch.object(e, "derive", side_effect=AssertionError("should not render")):
                e.reframe_one(f)

    def test_http_gallery_native_api_and_range(self):
        from kineticworld.export.local_preview import make_server
        import threading, json, urllib.request

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            c = fixture(base / "inputs")
            out = base / "results"
            out.mkdir()
            e.output_one(c, out, 640, 0, None, "auto", raw_only=True)
            module = types.SimpleNamespace(
                **{k: getattr(engine, k) for k in ["World", "Cloud", "Video", "look_at", "chase"]},
                Renderer=DummyRenderer,
            )
            server = make_server(out, 0, module)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                with urllib.request.urlopen(url + "/") as r:
                    page = r.read().decode()
                    self.assertIn("Cinematic_World.mp4", page)
                    self.assertIn("/view?scene=" + c.name + "&amp;mode=rgb", page)
                    self.assertIn(">Explore</a>", page)
                    self.assertNotIn("http://127.0.0.1:8767/view?", page)
                with urllib.request.urlopen(url + "/view?scene=" + c.name + "&mode=atlas") as r:
                    self.assertIn(b"Drag to orbit", r.read())
                with urllib.request.urlopen(
                    url + "/api/meta?scene=" + c.name + "&mode=replay"
                ) as r:
                    self.assertEqual(len(json.load(r)["times"]), 4)
                for mode in ("atlas", "replay", "layers", "rgb"):
                    request = {
                        "scene": c.name,
                        "mode": mode,
                        "index": 2,
                        "width": 640,
                        "camera": None,
                    }
                    for i in range(2):
                        req = urllib.request.Request(
                            url + "/api/frame",
                            data=json.dumps(request).encode(),
                            headers={"Content-Type": "application/json"},
                        )
                        with urllib.request.urlopen(req) as r:
                            self.assertTrue(r.read().startswith(b"\xff\xd8"))
                            cam = json.loads(r.headers["X-Camera"])
                        if i == 0:
                            cam["yaw"] += 0.5
                            request["camera"] = cam
                        else:
                            self.assertAlmostEqual(
                                cam["yaw"], request["camera"]["yaw"] % (2 * np.pi)
                            )
                req = urllib.request.Request(
                    url + "/" + c.name + "/Cinematic_World.mp4", headers={"Range": "bytes=0-99"}
                )
                with urllib.request.urlopen(req) as r:
                    self.assertEqual((r.status, len(r.read())), (206, 100))
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_real_4k_file_dimensions_with_injected_rasterizer(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            c = fixture(base / "inputs", "4k_sample")
            out = base / "results"
            out.mkdir()
            module = types.SimpleNamespace(
                **{k: getattr(engine, k) for k in ["World", "Cloud", "Video", "look_at", "chase"]},
                Renderer=DummyRenderer,
            )
            m = e.output_one(
                c,
                out,
                3840,
                1,
                None,
                "auto",
                derived=lambda root, world, w, n, fps: e.derive(root, world, w, n, fps, module),
            )
            for key in ("Spatial_Atlas", "Dynamic_Layers", "4D_Reconstruction"):
                self.assertEqual(
                    (m["assets"][key]["width"], m["assets"][key]["height"]), (3840, 2160)
                )
            self.assertEqual(m["assets"]["Cinematic_World"]["width"], 320)
            self.assertEqual(e.media_info(out / c.name / "Spatial_Atlas.mp4")["codec"], "h264")

    def test_raw_only_real_copy_and_failure_excludes_preview(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            c = fixture(base / "inputs", "any_other_log")
            out = base / "results"
            out.mkdir()
            m = e.output_one(c, out, 640, 0, None, "copy", raw_only=True)
            self.assertEqual(set(m["assets"]), {"Cinematic_World"})
            f = out / c.name
            self.assertFalse((f / "world/world_map.npz").samefile(c.world / "world_map.npz"))
            self.assertEqual(e.sha(f / "world/world_map.npz"), e.sha(c.world / "world_map.npz"))
            alternate = e.Capture("failed", c.run, c.world)

            def fail(*args):
                raise RuntimeError("test render fail")

            with self.assertRaises(RuntimeError):
                e.output_one(alternate, out, 640, 0, None, "auto", derived=fail)
            self.assertFalse((out / "failed").exists())
            self.assertTrue(any(out.glob(".partial_failed_*")))
            self.assertNotIn("partial_failed", e.preview(out).read_text())

    def test_capture_uses_original_runner_and_save_world(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            repo = base / "repo"
            (repo / "src/kineticworld/cli").mkdir(parents=True)
            (repo / "runs").mkdir()
            (repo / "src/kineticworld/cli/capture.py").write_text("# runner")
            config = base / "config.yaml"
            config.write_text("{}")
            log = base / "log"
            log.mkdir()
            src = fixture(base / "fixture")

            def runner(cmd, cwd, check):
                self.assertIn("--headless", cmd)
                self.assertNotIn("--no_record", cmd)
                self.assertEqual(Path(cwd), repo)
                world = Path(cmd[cmd.index("--save_world") + 1])
                tag = cmd[cmd.index("--name") + 1]
                shutil.copytree(src.world, world)
                shutil.copytree(src.run, repo / "runs" / ("run_" + tag))

            with patch.object(e.subprocess, "run", side_effect=runner):
                c = e.native_capture(config, log, base / "output", "custom", repo)
            self.assertEqual(c.name, "custom")
            self.assertTrue((c.world / "world_map.npz").is_file())


class PureTests(unittest.TestCase):
    def test_robust_camera_outliers_and_orientation(self):
        rng = np.random.default_rng(9)
        scene = np.column_stack(
            [rng.uniform(-80, 80, 20000), rng.uniform(-11, 11, 20000), rng.uniform(0, 12, 20000)]
        )
        xyz = np.vstack([scene, [[1e5, 2e5, 100000], [-2e5, -1e5, -100000]]])
        route = np.array([[-75, 0, 0], [75, 0, 0]])
        heading = e.map_heading(xyz, route)
        for top in (True, False):
            cam = e.fit_map_camera(xyz, route, heading, engine, top)
            T = e.camera_matrix(cam, engine)
            uv, depth = engine.project(scene, T, engine.fov(1920, 1080))
            fraction = (np.quantile(uv, 0.98, axis=0) - np.quantile(uv, 0.02, axis=0)) / [
                1920,
                1080,
            ]
            self.assertGreater(max(fraction), 0.68)
            self.assertLess(max(fraction), 0.94)
            self.assertGreater(
                np.mean(
                    (depth > 0)
                    & (uv[:, 0] >= 0)
                    & (uv[:, 0] < 1920)
                    & (uv[:, 1] >= 0)
                    & (uv[:, 1] < 1080)
                ),
                0.94,
            )
            self.assertLess(cam["distance"], 500)

    def test_interactive_native_calls_all_geometry(self):
        from kineticworld.export.local_preview import Preview

        class Inspect(DummyRenderer):
            def render(self, parts, T, w, h, **opts):
                self.parts = [len(p) for p in parts]
                self.T = T.copy()
                return super().render(parts, T, w, h, **opts)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            c = fixture(base)
            (base / c.name / "export_manifest.json").write_text('{"status":"complete"}')
            module = types.SimpleNamespace(
                **{k: getattr(engine, k) for k in ["World", "Cloud", "Video", "look_at", "chase"]},
                Renderer=Inspect,
            )
            v = Preview(base, module)
            for mode in ("atlas", "replay", "layers", "rgb"):
                meta = v.meta(c.name, mode)
                self.assertEqual(len(meta["times"]), 4)
                raw, cam = v.frame(c.name, mode, 3, 640, None)
                T = v.renderer.T.copy()
                cam["yaw"] += 0.4
                raw2, cam2 = v.frame(c.name, mode, 3, 640, cam)
                self.assertFalse(np.allclose(T, v.renderer.T))
                self.assertEqual(v.renderer.parts, [3] if mode == "atlas" else [3, 3])
                self.assertTrue(raw2.startswith(b"\xff\xd8"))

    def test_sample_and_rate(self):
        ticks = [types.SimpleNamespace(ns=i * 50_000_000) for i in range(10)]
        self.assertAlmostEqual(e.playback_fps(ticks, ticks), 20)
        s = e.sampled(ticks, 3)
        self.assertEqual(len(s), 3)
        self.assertEqual((s[0], s[-1]), (ticks[0], ticks[-1]))
        self.assertAlmostEqual(e.playback_fps(s, ticks), 6)
        for name in ("CON", "../", "NUL", "COM9"):
            with self.assertRaises(RuntimeError):
                e.slug(name)


class CinematicCameraTests(unittest.TestCase):
    def test_atlas_cross_stays_large_and_in_frame_despite_floaters(self):
        from kineticworld.export.camera import atlas_plan
        from kineticworld.export.camera import composition_support
        from kineticworld.export.camera import orientation

        rng = np.random.default_rng(42)
        horizontal = np.column_stack(
            [rng.uniform(-90, 90, 7000), rng.uniform(-8, 8, 7000), rng.uniform(-1, 12, 7000)]
        )
        branch = np.column_stack(
            [rng.uniform(-8, 8, 3400), rng.uniform(-55, 55, 3400), rng.uniform(-1, 15, 3400)]
        )
        geometry = np.vstack([horizontal, branch])
        q = np.vstack([geometry, [[1e5, 1e5, 5e4], [-2e5, 1e5, 1e5]]])
        route = np.array([[-80, 0, 0], [80, 0, 0]])
        plan = atlas_plan(q, route, 0, 100, 20)
        cameras, audits = zip(*plan)
        self.assertAlmostEqual(np.rad2deg(cameras[-1]["yaw"] - cameras[0]["yaw"]), 28)
        self.assertAlmostEqual(np.rad2deg(cameras[0]["pitch"]), 83)
        self.assertAlmostEqual(np.rad2deg(cameras[-1]["pitch"]), 56)
        self.assertEqual(cameras[0]["yaw"], cameras[1]["yaw"])
        self.assertEqual(cameras[-1]["yaw"], cameras[-2]["yaw"])
        self.assertLess(max(c["distance"] for c in cameras), 500)
        self.assertGreater(
            np.median(
                [max(a["support_width_fraction"], a["support_height_fraction"]) for a in audits]
            ),
            0.67,
        )
        self.assertTrue(all(a["support_inside_frame"] == 1.0 for a in audits))
        self.assertTrue(
            all(
                a["safe_horizontal_margin"] >= 0.069 and a["safe_vertical_margin"] >= 0.079
                for a in audits
            )
        )
        for cam in cameras[::10]:
            mat = e.camera_matrix(cam, engine)
            self.assertTrue(np.allclose(mat[:3, :3], orientation(cam["yaw"], cam["pitch"])))
            uv, z = engine.project(geometry, mat, engine.fov(3840, 2160))
            self.assertGreater(
                np.mean(
                    (z > 0)
                    & (uv[:, 0] >= 0)
                    & (uv[:, 0] < 3840)
                    & (uv[:, 1] >= 0)
                    & (uv[:, 1] < 2160)
                ),
                0.999,
            )

    def test_replay_smooth_camera_anticipates_checkpoint_growth(self):
        from kineticworld.export.camera import replay_plan

        rng = np.random.default_rng(12)
        maps = []
        for extent, center in [(15, 0), (35, 15), (62, 35)]:
            maps.append(
                types.SimpleNamespace(
                    xyz=np.column_stack(
                        [
                            rng.uniform(center - extent, center + extent, 2000),
                            rng.uniform(-10, 10, 2000),
                            rng.uniform(0, 10, 2000),
                        ]
                    )
                )
            )
        seq = []
        for j in range(90):
            T = np.eye(4)
            T[0, 3] = j * 0.65
            seq.append(types.SimpleNamespace(idx=j, pose=T, ns=j * 50000000))

        class World:
            snapshot_ids = [0, 30, 60]

            def static_at(self, t):
                return maps[t.idx // 30], (t.idx // 30) * 30

        cams, audits = zip(*replay_plan(World(), seq, 0, 20))
        self.assertTrue(all(a["support_inside_frame"] == 1 for a in audits))
        self.assertTrue(
            all(
                a["safe_horizontal_margin"] >= 0.069 and a["safe_vertical_margin"] >= 0.079
                for a in audits
            )
        )
        self.assertEqual(len({c["yaw"] for c in cams}), 1)
        logdistance = np.log([c["distance"] for c in cams])
        self.assertLessEqual(float(np.max(abs(np.diff(logdistance)))), 0.40 / 20 + 1e-9)
        center = np.array([c["target"] for c in cams])
        self.assertLess(float(np.max(np.linalg.norm(np.diff(center, n=2, axis=0), axis=1))), 5.0)
        self.assertGreater(cams[-1]["distance"], cams[0]["distance"])


if __name__ == "__main__":
    unittest.main()
