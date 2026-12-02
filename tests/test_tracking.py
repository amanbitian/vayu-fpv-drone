import json
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import synth_track as st  # noqa: E402
from spatial3d import tracking  # noqa: E402
from spatial3d.runner import CancelToken  # noqa: E402


class PhysicsTests(unittest.TestCase):
    def test_focal_length(self):
        self.assertAlmostEqual(tracking.focal_px(1000, 90), 500.0, places=6)

    def test_range_and_closing_from_size_growth(self):
        f, S = 500.0, 3.0
        # size 30 px -> 50 m; growing 10%/s -> closing = R * du
        st_ = np.array([320.0, 240.0, math.log(30.0), 0.0, 0.0, 0.10])
        d = tracking.derive(st_, np.eye(3), f, S, 320.0, 240.0)
        self.assertAlmostEqual(d["rng"], 50.0, places=6)
        self.assertAlmostEqual(d["cls"], 5.0, places=6)
        self.assertAlmostEqual(d["ttc"], 10.0, places=6)
        self.assertAlmostEqual(d["az"], 0.0, places=6)

    def test_lateral_velocity_and_unknown_size(self):
        f = 500.0
        s = np.array([320.0, 240.0, math.log(25.0), 50.0, -25.0, 0.0])  # px/s
        d = tracking.derive(s, np.eye(3), f, 2.5, 320.0, 240.0)           # R = 50 m
        self.assertAlmostEqual(d["hz"], 5.0, places=6)                    # 50/500*50
        self.assertAlmostEqual(d["vs"], 2.5, places=6)                    # image up = +
        d2 = tracking.derive(s, np.eye(3), f, 0.0, 320.0, 240.0)
        self.assertNotIn("rng", d2)

    def test_kalman_converges_on_constant_velocity(self):
        kf = tracking.CVKalman((0, 0, 0), 20, 640, 50.0 ** 2, 0.3 ** 2)
        rng = np.random.default_rng(0)
        for k in range(1, 90):
            kf.predict(1 / 30)
            t = k / 30
            kf.update((40 * t + rng.normal(0, 1), -10 * t + rng.normal(0, 1), 0.2 * t + rng.normal(0, .03)),
                      [1, 1, .03 ** 2])
        self.assertTrue(np.all(np.abs(kf.x[3:] - np.array([40, -10, 0.2])) < np.array([4, 4, 0.06])), kf.x[3:])

    def test_rts_smoother_reduces_error(self):
        kf = tracking.CVKalman((0, 0, 0), 20, 640, 40.0 ** 2, 0.2 ** 2)
        rng = np.random.default_rng(1)
        xf, Pf, xp, Pp, Fs, truth = [kf.x.copy()], [kf.P.copy()], [kf.x.copy()], [kf.P.copy()], [np.eye(6)], [0.0]
        for k in range(1, 120):
            F = kf.predict(1 / 30)
            xp.append(kf.x.copy()); Pp.append(kf.P.copy()); Fs.append(F)
            tt = k / 30
            kf.update((30 * tt + rng.normal(0, 2), rng.normal(0, 2), rng.normal(0, .04)), [4, 4, .04 ** 2])
            xf.append(kf.x.copy()); Pf.append(kf.P.copy()); truth.append(30 * tt)
        xs, _ = tracking.rts_smooth(xf, Pf, xp, Pp, Fs)
        tv = np.array(truth)
        e_f = np.abs(np.array([x[0] for x in xf]) - tv)[5:-1].mean()
        e_s = np.abs(np.array([x[0] for x in xs]) - tv)[5:-1].mean()
        self.assertLess(e_s, e_f)


class TrackingGroundTruthTests(unittest.TestCase):
    """Track a synthetic target and compare against exact range / closing rate / TTC."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cls.video = st.render(d / "t.mp4", dur=8.0)
        prm = tracking.TrackParams(box=st.initial_box(), size_m=st.SIZE_M,
                                   hfov_deg=math.degrees(2 * math.atan(320 / st.F_PX)),
                                   crop="none", proc_side=640)
        logs = []
        cls.summary = tracking.run(cls.video, prm, d / "out", log=logs.append, token=CancelToken(),
                                   progress=lambda *_: None)
        cls.track = json.loads((d / "out" / "track.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_stays_locked(self):
        self.assertGreater(self.summary["locked_pct"], 90.0)
        self.assertEqual(self.summary["lost_events"], 0)

    def test_estimates_match_ground_truth(self):
        c = self.track["cols"]
        t = np.array(c["t"])
        keep = (t > 1.0) & (t < 7.0)                     # let the filter settle
        gt = [st.truth_metrics(x) for x in t[keep]]
        rng_err = np.median([abs(a - g["rng"]) / g["rng"] for a, g in zip(np.array(c["rng_s"])[keep], gt)])
        cls_err = np.median([abs(a - g["cls"]) for a, g in zip(np.array(c["cls_s"])[keep], gt)])
        ttc_err = np.median([abs(a - g["ttc"]) / g["ttc"] for a, g in zip(np.array(c["ttc_s"])[keep], gt)])
        hz_err = np.median([abs(a - g["hz"]) for a, g in zip(np.array(c["hz"])[keep], gt)])
        self.assertLess(rng_err, 0.10, f"range error {rng_err:.3f}")
        self.assertLess(cls_err, 2.5, f"closing-rate error {cls_err:.2f} m/s")
        self.assertLess(ttc_err, 0.25, f"TTC error {ttc_err:.3f}")
        self.assertLess(hz_err, 4.0, f"lateral error {hz_err:.2f} m/s")

    def test_position_and_prediction(self):
        c, p = self.track["cols"], self.track["pred"]
        W, H = 640, 480
        t = np.array(c["t"])
        # reported box centre vs truth (truth includes the camera pan/rotation applied in the renderer)
        errs = []
        for i, ti in enumerate(t):
            if ti < 1.0:
                continue
            m = st.truth_metrics(ti)
            ang = math.radians(2.0 * math.sin(ti))
            shift = np.array([60 * math.sin(0.8 * ti), 25 * math.sin(1.3 * ti)])
            R2 = np.array([[math.cos(ang), math.sin(ang)], [-math.sin(ang), math.cos(ang)]])
            pt = R2 @ np.array([m["px"] + 0, m["py"] + 0]) + np.array([W / 2, H / 2]) + shift
            errs.append(math.hypot(c["x"][i] * W - pt[0], c["y"][i] * H - pt[1]))
        self.assertLess(np.median(errs), 4.0, f"position error {np.median(errs):.2f}px")
        # +1 s prediction vs where the box actually is 1 s later (camera assumed static: compare in sync only
        # for the stabilised x trend) -> check the predicted range is close to the true range 1 s later
        k = int(np.searchsorted(t, 4.0))
        j = int(np.searchsorted(t, 5.0))
        true_future = st.truth_metrics(t[j])["rng"]
        self.assertLess(abs(p[0]["rng"][k] - true_future) / true_future, 0.15)

    def test_prediction_backtest(self):
        """Velocity-based prediction must beat 'stays put' on a genuinely moving target, and the
        calibrated uncertainty must be stored for the HUD."""
        bt = self.summary["prediction"]
        cv, st = bt["models"]["cv"]["median_px"][0], bt["models"]["static"]["median_px"][0]
        self.assertGreater(bt["n"][0], 100)
        self.assertLess(cv, 0.6 * st, (cv, st))
        self.assertTrue(self.summary["motion_consistent"])
        self.assertEqual(len(bt["cov_scale"]), 3)
        cov = self.track["pred"][0]["cov"][50]
        self.assertTrue(cov[0] > 0 and cov[2] > 0 and cov[0] * cov[2] >= cov[1] ** 2)   # valid covariance
        self.assertIsNotNone(self.track["cols"]["rz_s"][50])                              # relative 3D track

    def test_outputs_have_expected_shape(self):
        n = len(self.track["cols"]["t"])
        for k, v in self.track["cols"].items():
            self.assertEqual(len(v), n, k)
        self.assertEqual(len(self.track["pred"]), 3)
        self.assertIn("not absolute", self.track["meta"]["note"])


class RobustnessTests(unittest.TestCase):
    def test_target_vanishing_does_not_diverge(self):
        """Regression: coasting after a loss once extrapolated log-size exponentially and crashed OpenCV."""
        import cv2
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            base = st.render(d / "base.mp4", dur=3.0)
            cap = cv2.VideoCapture(str(base))
            vid = d / "vanish.mp4"
            vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
            rng = np.random.default_rng(0)
            n = 0
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                vw.write(fr)
                n += 1
            for _ in range(240):                      # 8 s of unrelated noise after the target is gone
                vw.write((rng.random((480, 640, 3)) * 255).astype(np.uint8))
            vw.release(); cap.release()
            prm = tracking.TrackParams(box=st.initial_box(), size_m=st.SIZE_M, hfov_deg=65.0,
                                       crop="none", proc_side=640)
            summ = tracking.run(vid, prm, d / "o", log=lambda m: None, token=CancelToken(),
                                progress=lambda *_: None)
            c = json.loads((d / "o" / "track.json").read_text())["cols"]
            for k in ("x", "y", "w", "h"):
                arr = np.array(c[k], dtype=float)
                self.assertTrue(np.all(np.isfinite(arr)), k)
            self.assertTrue(np.all(np.abs(np.array(c["x"])) < 2) and np.all(np.abs(np.array(c["y"])) < 2))
            self.assertTrue(np.all(np.array(c["w"]) < 1.5))
            self.assertGreaterEqual(summ["lost_events"], 1)
            self.assertIn(summ["quality"], ("partial", "poor"))
            self.assertGreater(summ["coast_lost_pct"], 30)


def image_truth(t, w=640, h=480):
    """Target centre in the rendered image (same maths as synth_track.render)."""
    import cv2
    P, _ = st.truth(t)
    ang = 2.0 * math.sin(1.0 * t)
    shift = np.array([60 * math.sin(0.8 * t), 25 * math.sin(1.3 * t)])
    p = np.array([st.F_PX * P[0] / P[2] + w / 2, st.F_PX * P[1] / P[2] + h / 2])
    R2 = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return R2[:, :2] @ p + R2[:, 2] + shift, st.SIZE_M * st.F_PX / P[2]


class KeyframeAndOverlayTests(unittest.TestCase):
    def test_keyframe_recovers_after_hard_cut(self):
        """Edited footage: at t=2.5 s the picture jumps 170 px sideways (a cut). Without help the tracker
        loses the target; a single keyframe box at the cut puts it back on the target."""
        import cv2
        DX, TCUT = 170, 2.5
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            base = st.render(d / "base.mp4", dur=5.0)
            cap = cv2.VideoCapture(str(base))
            vid = d / "cut.mp4"
            vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
            k = 0
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                if k / 30 >= TCUT:
                    fr = np.roll(fr, DX, axis=1)
                vw.write(fr); k += 1
            vw.release(); cap.release()
            tk = math.ceil(TCUT * 30) / 30
            c, s = image_truth(tk)
            key = [tk, (c[0] + DX - s / 2) / 640, (c[1] - s / 2) / 480, s / 640, s / 480]

            def run(keys):
                prm = tracking.TrackParams(box=st.initial_box(), size_m=st.SIZE_M, hfov_deg=65.0, crop="none",
                                           proc_side=640, keyframes=tuple(keys))
                out = d / ("k" if keys else "n")
                tracking.run(vid, prm, out, log=lambda m: None, token=CancelToken(), progress=lambda *_: None)
                T = json.loads((out / "track.json").read_text())
                cc, t = T["cols"], np.array(T["cols"]["t"])
                errs = [math.hypot(cc["x"][i] * 640 - (image_truth(ti)[0][0] + DX), cc["y"][i] * 480 - image_truth(ti)[0][1])
                        for i, ti in enumerate(t) if 3.0 <= ti <= 4.8]
                return float(np.median(errs)), T
            e_key, Tk = run([key])
            e_none, _ = run([])
        self.assertLess(e_key, 6.0, f"with keyframe: {e_key:.1f}px")
        self.assertGreater(e_none, 3 * e_key, f"without keyframe: {e_none:.1f}px vs {e_key:.1f}px")
        self.assertEqual(sum(Tk["cols"]["key"]), 1)
        self.assertEqual(Tk["summary"]["keyframes_used"], 1)

    def test_matcher_ignores_burned_in_overlay(self):
        """A screen-fixed overlay that looks like the target must not be chosen as the target."""
        rng = np.random.default_rng(0)
        g = (rng.random((240, 320)) * 60 + 60).astype(np.uint8)
        tpl = (rng.random((20, 20)) * 255).astype(np.uint8)
        g[100:120, 100:120] = tpl                       # burned-in copy (overlay), right at the prediction
        g[100:120, 170:190] = tpl                       # the real target, 70 px away
        bg = np.full(g.shape, 255, np.uint8); bg[95:125, 95:125] = 0        # static-overlay map
        prm = tracking.TrackParams(box=(0, 0, 0.1, 0.1))
        trk = tracking.Tracker(g, (170, 100, 20, 20), prm, 300.0, bg_mask=bg)
        score, ctr, _, _ = trk._match(g, np.array([110.0, 110.0, 1.0]), 20.0, 90.0, [tpl])
        self.assertGreater(score, 0.9)
        self.assertAlmostEqual(ctr[0], 180.0, delta=1.5)
        trk2 = tracking.Tracker(g, (170, 100, 20, 20), prm, 300.0, bg_mask=None)
        _, ctr2, _, _ = trk2._match(g, np.array([110.0, 110.0, 1.0]), 20.0, 90.0, [tpl])
        self.assertAlmostEqual(ctr2[0], 110.0, delta=1.5)   # without the map it would have taken the overlay


class TrackApiValidationTests(unittest.TestCase):
    def test_keyframe_and_model_validation(self):
        from fastapi.testclient import TestClient
        from spatial3d.app import create_app
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            c = TestClient(create_app(Path(d) / "data", runner=lambda *a: {}))
            base = {"box_x": 0.4, "box_y": 0.4, "box_w": 0.1, "box_h": 0.1}
            vid = ("v.mp4", b"\x00" * 64, "video/mp4")
            bad = [json.dumps([[1.0, 0.95, 0.5, 0.1, 0.1]]),          # box leaves the frame
                   json.dumps([[1.0, 0.5, 0.5]]),                      # wrong arity
                   "not json"]
            for kf in bad:
                r = c.post("/api/track", data={**base, "keyframes": kf}, files={"video": vid})
                self.assertEqual(r.status_code, 400, kf)
            r = c.post("/api/track", data={**base, "pred_model": "magic"}, files={"video": vid})
            self.assertEqual(r.status_code, 400)
            r = c.post("/api/track", data={**base, "keyframes": json.dumps([[2.0, 0.5, 0.5, 0.1, 0.1], [1.0, 0.2, 0.2, 0.1, 0.1]]),
                                           "pred_model": "ca"}, files={"video": vid})
            self.assertEqual(r.status_code, 200, r.text)
            t = r.json()["params"]["track"]
            self.assertEqual([k[0] for k in t["keyframes"]], [1.0, 2.0])     # sorted by time
            self.assertEqual(t["pred_model"], "ca")
            for _ in range(50):                                   # let the worker finish before cleanup
                if c.get(f"/api/jobs/{r.json()['id']}").json()["status"] not in ("queued", "running"):
                    break
                time.sleep(0.05)


class LayoutTests(unittest.TestCase):
    def test_autocrop_detects_letterbox(self):
        import cv2
        with tempfile.TemporaryDirectory() as d:
            vid = Path(d) / "lb.mp4"
            base = st.render(Path(d) / "base.mp4", dur=2.0)
            cap = cv2.VideoCapture(str(base))
            vw = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 960))
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                canvas = np.zeros((960, 640, 3), np.uint8)
                canvas[240:720] = fr                    # video in the middle band, black bars above/below
                vw.write(canvas)
            vw.release(); cap.release()
            lay = tracking.probe_layout(vid)
            x, y, w, h = lay["crop"]
            self.assertAlmostEqual(y, 0.25, delta=0.04)
            self.assertAlmostEqual(h, 0.5, delta=0.05)


if __name__ == "__main__":
    unittest.main()
