import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from spatial3d.fpv import dynamics as dyn  # noqa: E402
from spatial3d.fpv.dataset import COLS  # noqa: E402
from spatial3d.fpv.env import VecEnv  # noqa: E402
from spatial3d.fpv.policy import NumpyPolicy  # noqa: E402


def fake_flight(n=400, seed=0):
    """A recorded-flight payload produced by rolling the real env (hover + gentle forward pitch)."""
    env = VecEnv(1, seed=seed, auto_reset=False, ground_start=0.0)
    cols = {c: [] for c in COLS}
    for k in range(n):
        a = np.array([[0.0, 0.2, 0.0, dyn.HOVER_STICK + 0.02]])
        S = env.S
        vals = [k * 0.02, *a[0, :4], *a[0, :4], *S.p[0], *S.v[0], *S.q[0], *S.w[0], S.thr[0], env.idx[0], 0, 0, 0, 1]
        for c, v in zip(COLS, vals):
            cols[c].append(float(v))
        env.step(a)
    track = {"gates": [{"pos": env.gpos[0, i].tolist(), "normal": env.gnrm[0, i].tolist()} for i in range(env.G)],
             "radius": float(env.rad[0]), "obstacles": [], "start": {"pos": [0, 0, 0], "yaw": 0}}
    meta = {"name": "unit-test flight", "source": "sim-manual", "track": track, "summary": {"crashed": False}}
    return meta, {"dt": 0.02, "cols": cols}


class FlightApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from spatial3d.app import create_app
        cls.tmp = tempfile.TemporaryDirectory()
        cls.client = TestClient(create_app(Path(cls.tmp.name) / "data"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def post(self, meta, log, video=None):
        files = {"log": ("log.json", json.dumps(log), "application/json")}
        if video is not None:
            files["video"] = ("video.webm", video, "video/webm")
        return self.client.post("/api/flights", data={"meta": json.dumps(meta)}, files=files)

    def test_spec_and_track(self):
        spec = self.client.get("/api/fpv/spec").json()
        self.assertEqual(spec["obs_dim"], 23)
        t = self.client.get("/api/fpv/track?seed=4&gates=5&difficulty=0.5&obstacles=3").json()
        self.assertEqual(len(t["gates"]), 5)
        self.assertEqual(len(t["obstacles"]), 3)
        self.assertEqual(self.client.get("/api/fpv/track?seed=4&gates=99").status_code, 400)

    def test_flight_roundtrip(self):
        meta, log = fake_flight()
        r = self.post(meta, log, video=b"\x1aE\xdf\xa3fakewebm")
        self.assertEqual(r.status_code, 200, r.text)
        f = r.json()
        self.assertTrue(f["has_video"])
        self.assertEqual(f["summary"]["rows"], 400)
        self.assertGreater(f["summary"]["max_alt_m"], 0.5)
        fid = f["id"]
        self.assertTrue(any(x["id"] == fid for x in self.client.get("/api/flights").json()))
        self.assertNotIn("track", self.client.get("/api/flights").json()[0])           # list is lightweight
        full = self.client.get(f"/api/flights/{fid}").json()
        self.assertEqual(len(full["track"]["gates"]), 6)
        got = self.client.get(f"/api/flights/{fid}/log").json()
        self.assertEqual(len(got["cols"]["t"]), 400)
        csv = self.client.get(f"/api/flights/{fid}/export.csv").text.splitlines()
        self.assertEqual(csv[0].split(","), COLS)
        self.assertEqual(len(csv), 401)
        self.assertEqual(self.client.get(f"/api/flights/{fid}/video").content, b"\x1aE\xdf\xa3fakewebm")
        self.assertEqual(self.client.delete(f"/api/flights/{fid}").status_code, 200)
        self.assertEqual(self.client.get(f"/api/flights/{fid}").status_code, 404)

    def test_gzip_cache_is_correct_and_invalidated(self):
        import gzip as _gz
        meta, log = fake_flight(2000)                    # large enough log
        fid = self.post(meta, log).json()["id"]
        d = Path(self.tmp.name) / "data" / "flights" / fid
        r1 = self.client.get(f"/api/flights/{fid}/log", headers={"Accept-Encoding": "gzip"})
        self.assertEqual(len(r1.json()["cols"]["t"]), 2000)
        cache = d / "log.json.gz"
        self.assertTrue(cache.is_file())
        self.assertEqual(_gz.decompress(cache.read_bytes()), (d / "log.json").read_bytes())
        m1 = cache.stat().st_mtime_ns
        self.client.get(f"/api/flights/{fid}/log", headers={"Accept-Encoding": "gzip"})
        self.assertEqual(cache.stat().st_mtime_ns, m1)                       # reused, not recompressed
        time.sleep(0.02)
        src = json.loads((d / "log.json").read_text()); src["cols"]["t"] = src["cols"]["t"][:10]
        (d / "log.json").write_text(json.dumps(src))                         # source changes -> rebuilt
        r3 = self.client.get(f"/api/flights/{fid}/log", headers={"Accept-Encoding": "gzip"})
        self.assertEqual(len(r3.json()["cols"]["t"]), 10)
        self.client.delete(f"/api/flights/{fid}")

    def test_validation(self):
        meta, log = fake_flight(50)
        bad = {"cols": {k: v for k, v in log["cols"].items() if k != "pz"}}
        self.assertEqual(self.post(meta, bad).status_code, 400)
        short = {"cols": {k: v[:5] for k, v in log["cols"].items()}}
        self.assertEqual(self.post(meta, short).status_code, 400)
        ragged = {"cols": {**log["cols"], "px": log["cols"]["px"][:-3]}}
        self.assertEqual(self.post(meta, ragged).status_code, 400)
        nan = {"cols": {**log["cols"], "px": [None] + log["cols"]["px"][1:]}}
        self.assertEqual(self.post(meta, nan).status_code, 400)
        self.assertEqual(self.post({"name": "x"}, log).status_code, 400)                  # no track
        self.assertEqual(self.client.get("/api/flights/../../etc").status_code, 404)

    def test_train_validation(self):
        r = self.client.post("/api/train", json={"total_steps": 5})
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/api/train", json={"wind_sigma": 99})
        self.assertEqual(r.status_code, 400)


class TrainJobTests(unittest.TestCase):
    """Real end-to-end: API -> worker -> training subprocess -> policy usable by the numpy runtime."""

    def test_training_job_with_imitation(self):
        from fastapi.testclient import TestClient
        from spatial3d.app import create_app
        with tempfile.TemporaryDirectory() as d:
            c = TestClient(create_app(Path(d) / "data"))
            meta, log = fake_flight(300)
            fid = c.post("/api/flights", data={"meta": json.dumps(meta)},
                         files={"log": ("log.json", json.dumps(log), "application/json")}).json()["id"]
            r = c.post("/api/train", json={"total_steps": 100_000, "num_envs": 64, "flights": [fid], "bc_epochs": 3,
                                           "threads": 2, "name": "unit"})
            self.assertEqual(r.status_code, 200, r.text)
            jid = r.json()["id"]
            for _ in range(240):
                j = c.get(f"/api/jobs/{jid}").json()
                if j["status"] in ("done", "failed", "cancelled"):
                    break
                time.sleep(0.5)
            self.assertEqual(j["status"], "done", j.get("error"))
            self.assertEqual(j["summary"]["imitation_flights"], 1)
            self.assertIsNotNone(j["summary"]["bc"])
            names = {a["path"] for a in j["artifacts"]}
            self.assertTrue({"policy.json", "progress.csv", "summary.json"} <= names)
            pol = c.get("/api/policies").json()
            self.assertEqual([p["id"] for p in pol], [jid])
            p = NumpyPolicy.load(Path(d) / "data" / jid / "out" / "policy.json")
            a = p(np.zeros((3, 23)))
            self.assertEqual(a.shape, (3, 4))
            self.assertTrue(np.all(np.abs(a) <= 1.0))

    def test_training_can_be_cancelled(self):
        from fastapi.testclient import TestClient
        from spatial3d.app import create_app
        with tempfile.TemporaryDirectory() as d:
            c = TestClient(create_app(Path(d) / "data"))
            jid = c.post("/api/train", json={"total_steps": 200_000_000, "threads": 2}).json()["id"]
            for _ in range(60):
                if c.get(f"/api/jobs/{jid}").json()["status"] == "running":
                    break
                time.sleep(0.25)
            time.sleep(3)
            self.assertEqual(c.post(f"/api/jobs/{jid}/cancel").status_code, 200)
            for _ in range(60):
                st = c.get(f"/api/jobs/{jid}").json()["status"]
                if st == "cancelled":
                    break
                time.sleep(0.25)
            self.assertEqual(st, "cancelled")


if __name__ == "__main__":
    unittest.main()
