"""Liftoff integration: replay decoding, frame conversion, UDP telemetry, API, flight features.

Ground truth comes from the app's own quad simulator: a trajectory is flown, converted into Liftoff's
Unity frame and encoded exactly like Liftoff stores it (replay XML) or streams it (UDP), then decoded."""
import base64
import json
import socket
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from spatial3d import features, liftoff as L  # noqa: E402
from spatial3d.fpv import dynamics as dyn  # noqa: E402


def fly(n=300, seed=0, dt=0.1):
    """Simulated flight sampled every `dt` s: app-frame t, p, q(wxyz), sticks(app)."""
    rng = np.random.default_rng(seed)
    S = dyn.QuadState(1)
    S.set(0, [0, 0, 0.0], [0, 0, 0], [1, 0, 0, 0])
    sub = int(round(dt / dyn.DT))
    T, P, Q, ST = [], [], [], []
    a = np.array([0.0, 0.0, 0.0, -1.0])
    for k in range(n):
        if k > 5:
            a = np.clip(a + rng.normal(0, 0.25, 4) * [1, 1, 1, 0.3], -1, 1)
            a[3] = np.clip(a[3], -0.3, 0.4)
        T.append(k * dt); P.append(S.p[0].copy()); Q.append(S.q[0].copy()); ST.append(a.copy())
        for _ in range(sub):
            dyn.step(S, a[None])
    return np.array(T), np.array(P), np.array(Q), np.array(ST)


def app_to_unity(p, q_wxyz):
    R_o = dyn.quat_to_rot(q_wxyz)
    R_u = L.A_WORLD.T @ R_o @ L.B_BODY
    q = L._mat_to_quat_wxyz(R_u)
    return p @ L.A_WORLD, q[:, [1, 2, 3, 0]]            # positions (A is its own inverse), quat x,y,z,w


def sticks_to_liftoff(s):
    """Inverse of liftoff.sticks_to_app -> (thr01, yaw, pitch, roll)."""
    sg = L.STICK_SIGNS
    return (s[:, 3] + 1) / 2, s[:, 2] / sg["yaw"], s[:, 1] / sg["pitch"], s[:, 0] / sg["roll"]


def make_replay(path: Path, t, p_u, q_u, thr, yaw, pitch, roll, name="unit replay"):
    rec = np.column_stack([p_u, q_u, thr, yaw, pitch, roll, t + 500.0]).astype("<f4")
    blob = base64.b64encode(rec.tobytes()).decode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""<?xml version="1.0" encoding="utf-8"?>
<LocalGhostStatesRecording>
  <gameVersion>1.6.17</gameVersion><name>{name}</name><environment>TestField</environment>
  <gamemode>Race</gamemode><isCrashed>false</isCrashed><creationTime>20261202.120000</creationTime>
  <totalTime>{t[-1]:.3f}</totalTime><lapTimes><float>12.5</float><float>11.75</float></lapTimes>
  <droneConfiguration><name>Test quad</name><flightMode><selected>Acro</selected></flightMode></droneConfiguration>
  <stateLayout>POSITION_STICKS</stateLayout>
  <statesByte>{blob}</statesByte>
</LocalGhostStatesRecording>""", encoding="utf-8")


class ConversionTests(unittest.TestCase):
    def test_frame_roundtrip_and_upright(self):
        t, p, q, s = fly(80)
        p_u, q_u = app_to_unity(p, q)
        p2, R2, q2 = L.unity_to_app(p_u, q_u)
        np.testing.assert_allclose(p2, p, atol=1e-9)
        np.testing.assert_allclose(R2, dyn.quat_to_rot(q), atol=1e-9)
        # a level unity drone is level in the app frame, nose along unity +z = app +y
        _, R, _ = L.unity_to_app(np.zeros((1, 3)), np.array([[0, 0, 0, 1.0]]))
        np.testing.assert_allclose(R[0][:, 2], [0, 0, 1], atol=1e-12)
        np.testing.assert_allclose(R[0][:, 0], [0, 1, 0], atol=1e-12)

    def test_replay_decodes_to_ground_truth(self):
        t, p, q, s = fly(300, seed=1)
        p_u, q_u = app_to_unity(p, q)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "Recordings" / "Race" / "unit.xml"
            make_replay(f, t, p_u, q_u, *sticks_to_liftoff(s))
            info = L.replay_info(f)
            self.assertEqual((info["environment"], info["gamemode"], info["lap_times"]), ("TestField", "Race", [12.5, 11.75]))
            meta, log = L.replay_to_flight(f)
        c = {k: np.array(v) for k, v in log["cols"].items()}
        ground = np.percentile(p[:, 2], 1)
        np.testing.assert_allclose(np.c_[c["px"], c["py"], c["pz"] + ground], p, atol=2e-3)   # float32 storage
        np.testing.assert_allclose(np.abs(np.sum(np.c_[c["qw"], c["qx"], c["qy"], c["qz"]] * q, axis=1)), 1, atol=1e-5)
        np.testing.assert_allclose(np.c_[c["ar"], c["ap"], c["ay"], c["at"]], s, atol=1e-6)
        ac = meta["axis_check"]
        self.assertTrue(all(v > 0.5 for v in ac.values()), ac)       # each stick drives its own axis
        self.assertEqual(meta["track"]["gates"], [])
        self.assertTrue(any(e["type"] == "liftoff" for e in meta["events"]))

    def test_respawn_is_an_event_not_motion(self):
        t, p, q, s = fly(120, seed=2)
        p[60:] += np.array([300.0, 0, 0])                              # teleport
        p_u, q_u = app_to_unity(p, q)
        meta, log = L.to_flight(t, p_u, q_u, s, name="x", source="liftoff-replay", env={})
        self.assertEqual(sum(e["type"] == "reset" for e in meta["events"]), 1)
        self.assertLess(max(np.abs(log["cols"]["vx"])), 60)


class TelemetryTests(unittest.TestCase):
    def _send(self, port, t, p_u, q_attitude, s_l, vel_u):
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        thr, yaw, pitch, roll = s_l
        for i in range(len(t)):
            pkt = struct.pack("<f3f4f3f3f4f2f", t[i], *p_u[i], *q_attitude[i], *vel_u[i], 0.1, 0.2, 0.3,
                              thr[i], yaw[i], pitch[i], roll[i], 0.9, 16.2) + struct.pack("<B4f", 4, 1, 2, 3, 4)
            tx.sendto(pkt, ("127.0.0.1", port))
            if i % 50 == 0:
                time.sleep(0.01)
        tx.close()

    def _free_port(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]; s.close()
        return port

    def test_packet_layout(self):
        pkt = struct.pack("<f3f4f3f3f4f2f", *range(20)) + struct.pack("<B4f", 4, 1, 2, 3, 4)
        self.assertEqual(len(pkt), 97)                                  # matches the documented struct
        d = L.parse_packet(pkt, L.DEFAULT_FORMAT)
        self.assertEqual(d["Input"], [14.0, 15.0, 16.0, 17.0])       # 1 + 3 + 4 + 3 + 3 floats precede it
        self.assertEqual(d["MotorRPM"], [1.0, 2.0, 3.0, 4.0])
        with self.assertRaises(ValueError):
            L.parse_packet(pkt[:-4], L.DEFAULT_FORMAT)

    def test_recorder_both_attitude_orders(self):
        t, p, q, s = fly(200, seed=3, dt=0.02 * 3)
        p_u, q_u = app_to_unity(p, q)
        vel = np.gradient(p, t, axis=0) @ L.A_WORLD
        for order in ("xyzw", "wxyz"):
            port = self._free_port()
            rec = L.TelemetryRecorder(port)
            rec.start()
            att = q_u if order == "xyzw" else q_u[:, [3, 0, 1, 2]]
            self._send(port, t, p_u, att, sticks_to_liftoff(s), vel)
            time.sleep(0.4)
            rec.stop()
            self.assertGreater(rec.packets, 190)
            meta, log, raw = rec.to_flight("unit")
            self.assertEqual(meta["liftoff"]["attitude_order"], order)
            c = log["cols"]
            q2 = np.c_[c["qw"], c["qx"], c["qy"], c["qz"]]
            m = min(len(q2), len(q))
            np.testing.assert_allclose(np.abs(np.sum(q2[:m] * q[:m], axis=1)), 1, atol=1e-4)
            self.assertEqual(raw["MotorRPM"][0], [1.0, 2.0, 3.0, 4.0])
            self.assertEqual(rec.errors, 0)


class FeatureTests(unittest.TestCase):
    def test_flip_count_and_speed(self):
        n, dt = 400, 0.02
        t = np.arange(n) * dt
        w = np.zeros((n, 3)); w[100:200, 1] = 2 * np.pi / (100 * dt) * 2     # two full flips in 2 s
        ang = np.cumsum(w[:, 1]) * dt
        q = np.c_[np.cos(ang / 2), np.zeros(n), np.sin(ang / 2), np.zeros(n)]
        cols = {"t": t, "px": 5.0 * t, "py": 0 * t, "pz": 0 * t + 10, "vx": 0 * t + 5.0, "vy": 0 * t, "vz": 0 * t,
                "qw": q[:, 0], "qx": q[:, 1], "qy": q[:, 2], "qz": q[:, 3], "wx": w[:, 0], "wy": w[:, 1], "wz": w[:, 2],
                "ar": 0 * t, "ap": np.where(w[:, 1] > 0, 1.0, 0.0), "ay": 0 * t, "at": 0 * t + 0.8}
        f = features.compute(cols, {})
        self.assertAlmostEqual(f["attitude"]["flips_total"], 2.0, delta=0.05)
        self.assertEqual(f["attitude"]["inversions"], 2)
        self.assertAlmostEqual(f["motion"]["mean_speed_mps"], 5.0, delta=0.01)
        self.assertAlmostEqual(f["flight"]["path_m"], 5.0 * t[-1], delta=0.05)
        self.assertEqual(f["sticks"]["punch_outs"], 1)
        self.assertAlmostEqual(f["sticks"]["full_deflection_pitch_pct"], 25.0, delta=0.5)


class LiftoffApiTests(unittest.TestCase):
    def test_status_import_features_config(self):
        from fastapi.testclient import TestClient
        from spatial3d.app import create_app
        with tempfile.TemporaryDirectory() as d:
            lo = Path(d) / "Liftoff"
            t, p, q, s = fly(200, seed=4)
            p_u, q_u = app_to_unity(p, q)
            make_replay(lo / "Recordings" / "Race" / "a.xml", t, p_u, q_u, *sticks_to_liftoff(s), name="race a")
            make_replay(lo / "Recordings" / "FreeFlight" / "b.xml", t, p_u, q_u, *sticks_to_liftoff(s), name="free b")
            c = TestClient(create_app(Path(d) / "data", liftoff_root=lo))
            st = c.get("/api/liftoff/status").json()
            self.assertTrue(st["found"]); self.assertEqual(st["replays"], 2); self.assertIsNone(st["config"])
            reps = c.get("/api/liftoff/replays").json()
            r = c.post("/api/liftoff/replays/import", json={"files": [x["rel"] for x in reps] + ["../../evil.xml"]}).json()
            self.assertEqual(len(r["imported"]), 2)
            self.assertEqual(len(r["errors"]), 1)                       # path traversal refused
            again = c.post("/api/liftoff/replays/import", json={"files": [x["rel"] for x in reps]}).json()
            self.assertEqual(again["imported"], [])                     # already imported -> skipped
            self.assertTrue(all(x["imported_flight"] for x in c.get("/api/liftoff/replays").json()))
            fid = r["imported"][0]
            f = c.get(f"/api/flights/{fid}/features").json()
            self.assertGreater(f["motion"]["max_speed_mps"], 0.5)
            self.assertEqual(f["laps"]["count"], 2)
            csv = c.get("/api/flight-features.csv").text.splitlines()
            self.assertEqual(len(csv), 3)
            # telemetry config install / backup / remove
            self.assertEqual(c.post("/api/liftoff/config", json={"port": 80}).status_code, 400)
            c.post("/api/liftoff/config", json={"port": 9123})
            cfg = json.loads((lo / L.CONFIG_NAME).read_text())
            self.assertEqual(cfg, {"EndPoint": "127.0.0.1:9123", "StreamFormat": L.DEFAULT_FORMAT})
            r2 = c.post("/api/liftoff/config", json={"port": 9124}).json()
            self.assertIsNone(r2["backup"])                    # re-installing over our own file: nothing to back up
            r3 = c.delete("/api/liftoff/config").json()
            self.assertTrue(r3["removed"]); self.assertIsNone(r3["restored"])
            self.assertFalse((lo / L.CONFIG_NAME).exists())
            # bad ports are 400s, never 500s
            for bad in ("abc", 3.5, None, [1], True):
                self.assertEqual(c.post("/api/liftoff/config", json={"port": bad}).status_code, 400, bad)
            self.assertEqual(c.post("/api/liftoff/replays/import", json={"files": "x.xml"}).status_code, 400)
            # stop without start
            self.assertEqual(c.post("/api/liftoff/record/stop").status_code, 409)

    def test_config_restore_and_outside_edits(self):
        from fastapi.testclient import TestClient
        from spatial3d.app import create_app
        with tempfile.TemporaryDirectory() as d:
            lo = Path(d) / "Liftoff"; lo.mkdir()
            c = TestClient(create_app(Path(d) / "data", liftoff_root=lo))
            mine = '{"EndPoint": "127.0.0.1:7777", "StreamFormat": ["Position"]}'
            (lo / L.CONFIG_NAME).write_text(mine)
            r = c.post("/api/liftoff/config", json={"port": 9001}).json()
            self.assertTrue(r["backup"])
            c.post("/api/liftoff/config", json={"port": 9002})            # re-install keeps the ORIGINAL backup
            st = c.get("/api/liftoff/status").json()["config_state"]
            self.assertTrue(st["managed_by_app"] and st["previous_backup"])
            out = c.delete("/api/liftoff/config").json()
            self.assertTrue(out["removed"] and out["restored"])
            self.assertEqual((lo / L.CONFIG_NAME).read_text(), mine)     # the user's own settings are back
            self.assertEqual(list(lo.glob("*.bak-*")), [])
            # edited outside the app after installing -> left alone unless forced
            c.post("/api/liftoff/config", json={"port": 9003})
            (lo / L.CONFIG_NAME).write_text('{"EndPoint": "127.0.0.1:9999", "StreamFormat": ["Position"]}')
            self.assertTrue(c.get("/api/liftoff/status").json()["config_state"]["changed_since_install"])
            out = c.delete("/api/liftoff/config").json()
            self.assertFalse(out["removed"]); self.assertIn("changed outside", out["reason"])
            out = c.delete("/api/liftoff/config?force=true").json()
            self.assertTrue(out["removed"])
            self.assertEqual((lo / L.CONFIG_NAME).read_text(), mine)     # original still restored

    def test_live_recording_over_api(self):
        from fastapi.testclient import TestClient
        from spatial3d.app import create_app
        with tempfile.TemporaryDirectory() as d:
            lo = Path(d) / "Liftoff"; lo.mkdir()
            c = TestClient(create_app(Path(d) / "data", liftoff_root=lo))
            port = TelemetryTests()._free_port()
            c.post("/api/liftoff/config", json={"port": port})
            self.assertEqual(c.post("/api/liftoff/record/start", json={"name": "api session"}).status_code, 200)
            t, p, q, s = fly(150, seed=5, dt=0.04)
            p_u, q_u = app_to_unity(p, q)
            TelemetryTests()._send(port, t, p_u, q_u, sticks_to_liftoff(s), np.gradient(p, t, axis=0) @ L.A_WORLD)
            time.sleep(0.4)
            self.assertGreater(c.get("/api/liftoff/status").json()["recorder"]["packets"], 140)
            r = c.post("/api/liftoff/record/stop").json()
            self.assertTrue(r["saved"], r)
            self.assertEqual(r["flight"]["source"], "liftoff-telemetry")
            self.assertTrue((Path(d) / "data" / "flights" / r["flight"]["id"] / "raw.json").exists())


if __name__ == "__main__":
    unittest.main()
