import io
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import synth  # noqa: E402
from spatial3d import config, geometry, tools, video  # noqa: E402
from spatial3d.jobs import JobStore, Worker  # noqa: E402
from spatial3d.runner import Cancelled, CancelToken  # noqa: E402


class GeometryTests(unittest.TestCase):
    def test_camera_center_identity_and_translation(self):
        c = geometry.camera_center([1, 0, 0, 0], [1, 2, 3])
        np.testing.assert_allclose(c, [-1, -2, -3])

    def test_camera_center_rotated(self):
        # 90 deg about Y: R maps world x -> -z in camera. center = -R^T t
        s = np.sqrt(0.5)
        q = [s, 0, s, 0]
        R = geometry.quat_to_rot(*q)
        t = np.array([0.5, -1.0, 2.0])
        np.testing.assert_allclose(geometry.camera_center(q, t), -R.T @ t, atol=1e-9)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)

    def test_colmap_text_parse_and_scene(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "cameras.txt").write_text("# c\n1 SIMPLE_RADIAL 640 480 500 320 240 0.01\n")
            (d / "images.txt").write_text(
                "# i\n1 1 0 0 0 0 0 0 1 00002.jpg\n1.0 2.0 -1\n"
                "2 1 0 0 0 -1 0 0 1 00001.jpg\n\n"
                "3 1 0 0 0 -2 0 0 1 00010.jpg\n\n")
            (d / "points3D.txt").write_text(
                "# p\n1 0.0 0.0 1.0 255 0 0 0.5 1 1\n2 1.0 1.0 2.0 0 255 0 0.7 1 1\n"
                "3 5 5 5 0 0 255 9.0 1 1\n")
            cams = geometry.parse_cameras_txt(d / "cameras.txt")
            imgs = geometry.parse_images_txt(d / "images.txt")
            xyz, rgb, err = geometry.parse_points3d_txt(d / "points3D.txt")
            self.assertEqual(cams[1]["width"], 640)
            self.assertEqual(len(imgs), 3)
            self.assertEqual(len(xyz), 3)
            path = geometry.trajectory(imgs)
            # natural ordering by file name: 00001, 00002, 00010 -> x = 1, 0, 2
            self.assertEqual([p["name"] for p in path], ["00001.jpg", "00002.jpg", "00010.jpg"])
            self.assertAlmostEqual(geometry.path_length(path), 1 + 2, places=6)
            scene = geometry.build_scene(xyz, rgb, err, imgs, cams)
            self.assertEqual(scene["point_count"], 2)  # high-error point dropped
            self.assertEqual(len(scene["positions"]), 6)

    def test_ply_roundtrip(self):
        xyz = np.random.default_rng(0).random((50, 3)).astype(np.float32)
        rgb = np.random.default_rng(1).integers(0, 255, (50, 3)).astype(np.uint8)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.ply"
            geometry.write_ply(p, xyz, rgb)
            x2, c2 = geometry.read_ply_points(p)
            np.testing.assert_allclose(x2, xyz)
            np.testing.assert_array_equal(c2, rgb)


class VideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.room = synth.render_video(Path(cls.tmp.name) / "room.mp4", frames=60, size=(320, 240))
        cls.static = synth.render_static_video(Path(cls.tmp.name) / "static.mp4")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_probe(self):
        info = video.probe(self.room)
        self.assertEqual((info["width"], info["height"]), (320, 240))
        self.assertAlmostEqual(info["duration"], 2.0, delta=0.2)

    def test_sampling_respects_budget(self):
        p = config.PRESETS["draft"]
        self.assertEqual(video.plan_sampling(60, p), 1.0)
        self.assertAlmostEqual(video.plan_sampling(1000, p), 0.2)  # 200 frames / 1000 s
        self.assertEqual(video.scaled_size(3840, 2160, 1280), (1280, 720))

    def test_extract_filter_and_overlap(self):
        info = video.probe(self.room)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            tok = CancelToken()
            frames = video.extract_frames(self.room, d / "raw", fps=10, max_dim=1280, info=info,
                                          log=lambda m: None, token=tok, hard_cap=100)
            self.assertGreaterEqual(len(frames), 15)
            stats = video.filter_frames(frames, d / "keep", token=tok)
            self.assertGreater(stats["kept"], 10)
            ov = video.motion_overlap_hint(d / "keep")
            self.assertIn(ov["verdict"], ("good_overlap", "weak_overlap"))
            names = video.make_samples(d / "keep", d / "samples", n=4)
            self.assertGreaterEqual(len(names), 2)

    def test_static_footage_is_all_duplicates(self):
        info = video.probe(self.static)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            tok = CancelToken()
            frames = video.extract_frames(self.static, d / "raw", fps=10, max_dim=640, info=info,
                                          log=lambda m: None, token=tok, hard_cap=50)
            stats = video.filter_frames(frames, d / "keep", token=tok)
            self.assertLessEqual(stats["kept"], 3)  # codec noise may let a keyframe through
            self.assertGreater(stats["duplicates"], 5)
            a = video.assess(info, stats, video.motion_overlap_hint(d / "keep"))
            self.assertNotEqual(a["level"], "ok")


class JobTests(unittest.TestCase):
    def test_cancel_token(self):
        t = CancelToken()
        t.check()
        t.cancel()
        with self.assertRaises(Cancelled):
            t.check()

    def test_store_lifecycle_and_restart_marks_interrupted(self):
        with tempfile.TemporaryDirectory() as d:
            s = JobStore(Path(d))
            j = s.create(name="x", mode="footage", quality="draft", params={}, source="")
            s.update(j["id"], status="running")
            s2 = JobStore(Path(d))  # simulated restart
            self.assertEqual(s2.get(j["id"])["status"], "interrupted")
            with self.assertRaises(KeyError):
                s2.get("../etc")
            s2.delete(j["id"])
            self.assertEqual(s2.list(), [])

    def test_worker_runs_cancels_and_fails(self):
        with tempfile.TemporaryDirectory() as d:
            s = JobStore(Path(d))

            def runner(store, job, token):
                if job["name"] == "boom":
                    raise RuntimeError("kaboom")
                for _ in range(100):
                    time.sleep(0.02)
                    token.check()
                return {"ok": True}

            w = Worker(s, runner)
            ok = s.create(name="ok", mode="footage", quality="draft", params={}, source="")
            bad = s.create(name="boom", mode="footage", quality="draft", params={}, source="")
            slow = s.create(name="slow", mode="footage", quality="draft", params={}, source="")
            for j in (ok, bad, slow):
                w.submit(j["id"])
            self.assertTrue(self._wait(s, ok["id"], "done"))
            self.assertTrue(self._wait(s, bad["id"], "failed"))
            self.assertIn("kaboom", s.get(bad["id"])["error"])
            time.sleep(0.2)
            w.cancel(slow["id"])
            self.assertTrue(self._wait(s, slow["id"], "cancelled"))

    @staticmethod
    def _wait(store, jid, status, timeout=15):
        end = time.time() + timeout
        while time.time() < end:
            if store.get(jid)["status"] == status:
                return True
            time.sleep(0.05)
        return False


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from spatial3d.app import create_app
        cls.tmp = tempfile.TemporaryDirectory()
        cls.client = TestClient(create_app(Path(cls.tmp.name) / "data"))
        cls.video_path = synth.render_video(Path(cls.tmp.name) / "room.mp4", frames=60, size=(320, 240))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_ui_health_config(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Spatial3D", r.text)
        self.assertTrue(self.client.get("/api/health").json()["ok"])
        cfg = self.client.get("/api/config").json()
        self.assertEqual(set(cfg["presets"]), {"draft", "balanced", "detail"})
        self.assertTrue(cfg["modes"]["footage"]["available"])
        self.assertEqual(cfg["presets"]["balanced"]["max_frames"], 500)

    def test_rejects_bad_input(self):
        c = self.client
        r = c.post("/api/jobs", files={"video": ("a.txt", b"hi")}, data={"mode": "footage"})
        self.assertEqual(r.status_code, 400)
        r = c.post("/api/jobs", files={"video": ("a.mp4", b"hi")}, data={"mode": "nope"})
        self.assertEqual(r.status_code, 400)
        r = c.post("/api/jobs", files={"video": ("a.mp4", b"")}, data={"mode": "footage"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(c.get("/api/jobs/doesnotexist").status_code, 404)
        self.assertEqual(c.get("/api/jobs/..%2F..%2Fx/files/a").status_code, 404)

    def test_footage_job_end_to_end(self):
        c = self.client
        with open(self.video_path, "rb") as f:
            r = c.post("/api/jobs", files={"video": ("room.mp4", f, "video/mp4")},
                       data={"mode": "footage", "quality": "draft"})
        self.assertEqual(r.status_code, 200, r.text)
        jid = r.json()["id"]
        for _ in range(300):
            j = c.get(f"/api/jobs/{jid}").json()
            if j["status"] in ("done", "failed"):
                break
            time.sleep(0.1)
        self.assertEqual(j["status"], "done", j.get("error"))
        self.assertGreater(j["summary"]["kept_frames"], 0)
        rep = c.get(f"/api/jobs/{jid}/files/report.json").json()
        self.assertEqual(rep["video"]["width"], 320)
        self.assertGreaterEqual(len(rep["samples"]), 1)
        img = c.get(f"/api/jobs/{jid}/files/samples/{rep['samples'][0]}")
        self.assertEqual(img.headers["content-type"], "image/jpeg")
        self.assertIn("text", c.get(f"/api/jobs/{jid}/log").json())
        self.assertEqual(c.get(f"/api/jobs/{jid}/files/../job.json").status_code, 404)
        self.assertEqual(c.post(f"/api/jobs/{jid}/cancel").status_code, 409)
        self.assertEqual(c.delete(f"/api/jobs/{jid}").status_code, 200)
        self.assertEqual(c.get(f"/api/jobs/{jid}").status_code, 404)

    def test_track_endpoint_validation_and_end_to_end(self):
        import synth_track
        c = self.client
        vid = Path(self.tmp.name) / "trk.mp4"
        synth_track.render(vid, dur=4.0)
        bx, by, bw, bh = synth_track.initial_box()
        good = {"box_x": bx, "box_y": by, "box_w": bw, "box_h": bh, "size_m": 3.0, "hfov_deg": 65.0,
                "crop": "none", "t0": 0.0}
        for bad in ({"box_x": 1.5}, {"box_w": 0.0}, {"hfov_deg": 5}, {"crop": "weird"},
                    {"horizon_s": 99}, {"size_m": -1}, {"t0": 5, "t1": 2}):
            with open(vid, "rb") as f:
                r = c.post("/api/track", files={"video": ("t.mp4", f, "video/mp4")}, data={**good, **bad})
            self.assertEqual(r.status_code, 400, (bad, r.text))
        # tracking is not a reconstruction mode
        r = c.post("/api/jobs", files={"video": ("t.mp4", b"x")}, data={"mode": "track"})
        self.assertEqual(r.status_code, 400)
        with open(vid, "rb") as f:
            r = c.post("/api/track", files={"video": ("t.mp4", f, "video/mp4")}, data=good)
        self.assertEqual(r.status_code, 200, r.text)
        jid = r.json()["id"]
        for _ in range(600):
            j = c.get(f"/api/jobs/{jid}").json()
            if j["status"] in ("done", "failed"):
                break
            time.sleep(0.1)
        self.assertEqual(j["status"], "done", j.get("error"))
        self.assertGreater(j["summary"]["locked_pct"], 90)
        paths = {a["path"] for a in j["artifacts"]}
        self.assertTrue({"track.json", "track.csv"} <= paths)
        # JSON is gzip-compressed on the wire for big files
        r = c.get(f"/api/jobs/{jid}/files/track.json", headers={"Accept-Encoding": "gzip"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["version"], 1)
        # source video is served with HTTP Range support
        r = c.get(f"/api/jobs/{jid}/source", headers={"Range": "bytes=0-99"})
        self.assertEqual(r.status_code, 206)
        self.assertEqual(len(r.content), 100)
        self.assertEqual(c.get("/api/jobs/zzzz/source").status_code, 404)

    def test_missing_engine_blocks_job(self):
        import os
        old = os.environ.get("SPATIAL3D_COLMAP")
        os.environ["SPATIAL3D_COLMAP"] = "definitely-not-installed"
        try:
            r = self.client.post("/api/jobs", files={"video": ("a.mp4", b"x")},
                                 data={"mode": "pointcloud"})
            self.assertEqual(r.status_code, 409)
            self.assertIn("colmap", r.json()["detail"])
        finally:
            if old is None:
                os.environ.pop("SPATIAL3D_COLMAP")
            else:
                os.environ["SPATIAL3D_COLMAP"] = old


if __name__ == "__main__":
    unittest.main()
