"""CPU smoke tests: real encoded files and evidence contracts, NOT AV2/GPU qualification."""

from pathlib import Path
import json
import tempfile
import unittest
import shutil
import numpy as np
from PIL import Image
from reality_view.export.scene_renderer import main
from reality_view.export.scene_renderer import MODES
from reality_view.export.scene_renderer import CAMERAS
from reality_view.export.scene_renderer import read_pairs
from reality_view.export.scene_renderer import EvidenceError
from reality_view.export.scene_renderer import World


def fixture(root):
    world = root / "world"
    log = root / "log"
    pairs = root / "pairs"
    for d in (world / "ticks", world / "static", pairs):
        d.mkdir(parents=True)
    rng = np.random.default_rng(12)
    x, y = np.meshgrid(np.linspace(-20, 40, 135), np.linspace(-15, 15, 80))
    xyz = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)]).astype(np.float32)
    wall = np.column_stack(
        [rng.uniform(-20, 40, 8000), rng.choice([-12.0, 12.0], 8000), rng.uniform(0, 10, 8000)]
    ).astype(np.float32)
    xyz = np.concatenate([xyz, wall])
    rgb = np.stack(
        [
            np.clip((xyz[:, 0] + 20) * 3, 0, 255),
            np.clip((xyz[:, 1] + 15) * 6, 0, 255),
            np.clip(xyz[:, 2] * 18 + 45, 0, 255),
        ],
        1,
    ).astype(np.uint8)

    def save(p, xyz, rgb, **kw):
        np.savez(p, xyz=xyz, rgb=rgb, radius=np.full(len(xyz), 0.18, np.float16), **kw)

    save(world / "world_map.npz", xyz, rgb)
    samples = []
    for i in range(4):
        ns = 1_700_000_000_000_000_000 + i * 50_000_000
        pose = np.eye(4)
        pose[0, 3] = i * 2
        n = (i + 1) * len(xyz) // 4
        save(world / "static" / f"{i:05d}.npz", xyz[:n], rgb[:n])
        mov = rng.normal(size=(1500, 3)).astype(np.float32) * [1.4, 0.7, 0.4] + [10 + i, 3, 1]
        save(
            world / "ticks" / f"{i:05d}.npz",
            mov,
            np.tile([235, 60, 40], (len(mov), 1)),
            T_we=pose,
            t=ns / 1e9,
            t_ref=ns / 1e9,
            tick_ts_ns=ns,
        )
        samples.append(dict(ref_ts_ns=ns, obs_ts_ns=ns, pos=[10 + i, 3, 1], state_kind="MEASURED"))
        for j, c in enumerate(CAMERAS):
            d = log / "sensors" / "cameras" / c
            d.mkdir(parents=True, exist_ok=True)
            im = np.zeros((64, 96, 3), np.uint8)
            im[:, :] = (20 + j * 20, 80 + i * 25, 150)
            im[16:48, 20:70] = [200, 80, 20 + j * 20]
            Image.fromarray(im).save(d / f"{ns}.jpg")
        pre = pairs / f"{i:05d}"
        Image.fromarray(im).save(str(pre) + "_target.jpg")
        Image.fromarray(np.roll(im, 3, axis=1)).save(str(pre) + "_render.jpg")
        pre.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    tick=i,
                    ts_ns=ns,
                    cam=CAMERAS[0],
                    hold_out=CAMERAS[0],
                    log=str(log),
                    K=np.eye(3).tolist(),
                    T_wc=pose.tolist(),
                    shift=0,
                    lift=0,
                )
            )
        )
    tracks = root / "tracks.json"
    tracks.write_text(json.dumps({"objects": {"12": {"samples": samples}}}))
    return world, log, pairs, tracks


class SceneRendererTests(unittest.TestCase):
    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg for video smoke"
    )
    def test_all_sixteen_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            w, l, p, t = fixture(root)
            out = root / "output"
            rc = main(
                [
                    "--world",
                    str(w),
                    "--log",
                    str(l),
                    "--pairs",
                    str(p),
                    "--tracks",
                    str(t),
                    "--output",
                    str(out),
                    "--backend",
                    "points",
                    "--width",
                    "320",
                    "--frames",
                    "3",
                    "--fps",
                    "10",
                    "--quality-widths",
                    "128",
                    "256",
                    "320",
                ]
            )
            self.assertEqual(rc, 0, (out / "summary.json").read_text())
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["verified_outputs"], 16)
            self.assertFalse(summary["acceptance_pass"])
            for name in MODES:
                self.assertTrue((out / name / "demo.mp4").stat().st_size > 0, name)
                self.assertEqual(summary["results"][name]["decoded_frames"], 3)
                self.assertTrue((out / name / "middle.png").exists(), name)

            def rows(name):
                return json.loads((out / name / "frames.json").read_text())

            b = rows("bullet_time")
            self.assertEqual(len({r["tick"] for r in b}), 1)
            self.assertNotEqual(b[0]["camera_to_world"], b[1]["camera_to_world"])
            self.assertGreater(
                rows("progressive")[-1]["static_points"], rows("progressive")[0]["static_points"]
            )
            self.assertTrue(all(not r["target_feedback"] for r in rows("ground_truth")))
            self.assertEqual(
                rows("quality_comparison")[0]["render_sizes"], [[128, 72], [256, 144], [320, 180]]
            )
            self.assertTrue(any(r["visible_tracks"] > 0 for r in rows("trajectories")))
            self.assertTrue(all(len(r["camera_timestamps_ns"]) == 7 for r in rows("multi_camera")))

    def test_reject_not_held_out(self):
        with tempfile.TemporaryDirectory() as td:
            _, _, p, _ = fixture(Path(td))
            f = p / "00000.json"
            j = json.loads(f.read_text())
            j["hold_out"] = "ring_side_right"
            f.write_text(json.dumps(j))
            with self.assertRaises(EvidenceError):
                read_pairs(p)

    def test_reject_future_geometry(self):
        with tempfile.TemporaryDirectory() as td:
            w, _, _, _ = fixture(Path(td))
            f = w / "ticks/00000.npz"
            with np.load(f) as z:
                data = {k: z[k] for k in z.files}
            data["t_ref"] = float(data["t"]) + 1
            np.savez(f, **data)
            with self.assertRaises(EvidenceError):
                World(w)


if __name__ == "__main__":
    unittest.main()
