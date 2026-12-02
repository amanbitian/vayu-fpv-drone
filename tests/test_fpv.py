import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from spatial3d.fpv import dynamics as dyn  # noqa: E402
from spatial3d.fpv.dataset import COLS, to_pairs  # noqa: E402
from spatial3d.fpv.env import VecEnv, observe  # noqa: E402
from spatial3d.fpv.policy import NumpyPolicy  # noqa: E402
from spatial3d.fpv.track import gen_tracks, track_json  # noqa: E402

NODE = shutil.which("node")


class DynamicsTests(unittest.TestCase):
    def test_hover_stick_holds_altitude(self):
        S = dyn.QuadState(1)
        S.set(0, [0, 0, 5.0], [0, 0, 0], [1, 0, 0, 0], thr=0.25)
        for _ in range(300):
            dyn.step(S, np.array([[0, 0, 0, dyn.HOVER_STICK]]))
        self.assertAlmostEqual(S.p[0, 2], 5.0, places=6)

    def test_stick_directions(self):
        def fly(a, steps=40):
            S = dyn.QuadState(1)
            S.set(0, [0, 0, 20.0], [0, 0, 0], [1, 0, 0, 0], thr=0.25)
            for _ in range(steps):
                dyn.step(S, np.array([a]))
            return S
        fwd = fly([0, 0.3, 0, dyn.HOVER_STICK], 80)
        self.assertGreater(fwd.v[0, 0], 0.5, "pitch stick forward must accelerate along +x")
        right = fly([0.3, 0, 0, dyn.HOVER_STICK], 80)
        self.assertLess(right.v[0, 1], -0.5, "roll right must move toward -y (body right)")
        yaw = fly([0, 0, 0.5, dyn.HOVER_STICK], 40)
        self.assertLess(dyn.yaw_of(yaw.q)[0], -0.1, "yaw stick right turns clockwise (negative yaw)")
        climb = fly([0, 0, 0, 0.6], 50)
        self.assertGreater(climb.v[0, 2], 2.0)

    def test_ground_rules(self):
        S = dyn.QuadState(2)
        S.set(0, [0, 0, 0.0], [0, 0, 0], [1, 0, 0, 0])
        S.set(1, [0, 0, 6.0], [0, 0, 0], [1, 0, 0, 0])
        crashed = np.zeros(2, bool)
        for _ in range(200):
            crashed |= dyn.step(S, np.array([[0, 0, 0, -1.0]] * 2))
        self.assertFalse(crashed[0], "a disarmed quad resting on the ground is not a crash")
        self.assertTrue(crashed[1], "dropping from 6 m with motors off crashes")

    def test_quaternion_stays_unit(self):
        S = dyn.QuadState(4)
        S.set(np.arange(4), [0, 0, 50.0], 0, [1, 0, 0, 0], thr=0.25)
        rng = np.random.default_rng(0)
        for _ in range(500):
            dyn.step(S, rng.uniform(-1, 1, (4, 4)))
        np.testing.assert_allclose(np.linalg.norm(S.q, axis=1), 1.0, atol=1e-12)


class TrackAndEnvTests(unittest.TestCase):
    def test_tracks_valid_and_deterministic(self):
        a, b = track_json(5), track_json(5)
        self.assertEqual(a, b)
        self.assertNotEqual(a["gates"], track_json(6)["gates"])
        for g in a["gates"]:
            self.assertAlmostEqual(np.linalg.norm(g["normal"]), 1.0, places=3)
            self.assertGreaterEqual(g["pos"][2], 0.9 - 1e-6)
        self.assertEqual(len(track_json(3, obstacles=4)["obstacles"]), 4)

    def test_gate_pass_reward_and_miss(self):
        env = VecEnv(2, seed=0, auto_reset=False, ground_start=0.0)
        pos, nrm, rad = gen_tracks(2, np.random.default_rng(1), 6, 0.0)
        env.reset_idx(np.arange(2), tracks=(pos, nrm, rad))
        # env 0: fly through the centre; env 1: cross the plane 3 m off-centre
        for i, off in enumerate((0.0, 3.0)):
            c, n = pos[i, 0], nrm[i, 0]
            side = np.array([-n[1], n[0], 0.0])
            env.S.p[i] = c - n * 0.05 + side * off
            env.S.v[i] = n * 10.0
            env.S.q[i] = [1, 0, 0, 0]
            env.S.thr[i] = 0.25
        env.prev_dist[:] = np.linalg.norm(pos[:, 0] - env.S.p, axis=1)
        _, r, _, info = env.step(np.tile([0, 0, 0, dyn.HOVER_STICK], (2, 1)))
        self.assertEqual(list(env.idx), [1, 0])
        self.assertTrue(info["passed"][0] and not info["passed"][1])
        self.assertGreater(r[0], 7.0)

    def test_obs_shape_and_finite(self):
        env = VecEnv(64, seed=3)
        for _ in range(50):
            o, r, d, _ = env.step(np.random.default_rng(0).uniform(-1, 1, (64, 4)))
        self.assertEqual(o.shape, (64, 23))
        self.assertTrue(np.all(np.isfinite(o)) and np.all(np.isfinite(r)))

    def test_obstacle_collision_terminates(self):
        env = VecEnv(1, seed=0, obstacles=2, auto_reset=False, ground_start=0.0)
        b = env.obst[0, 0]
        env.S.p[0] = (b[0] + b[1]) / 2 + np.array([0, 0, 0.0]); env.S.p[0, 2] = 1.0
        env.S.v[0] = 0; env.S.thr[0] = 0.25
        _, _, d, info = env.step(np.array([[0, 0, 0, dyn.HOVER_STICK]]))
        self.assertTrue(d[0] and info["crashed"][0])


@unittest.skipIf(NODE is None, "node not installed")
class JsParityTests(unittest.TestCase):
    """The browser simulator must be the same machine as the training simulator."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        cls.n = 500
        acts = rng.uniform(-0.6, 0.6, (cls.n, 4))
        acts[:, 3] = np.clip(dyn.HOVER_STICK + 0.25 * np.sin(np.arange(cls.n) / 20.0) + rng.normal(0, 0.05, cls.n), -1, 1)
        acts[300:400, 3] = -1.0                              # fall -> ground contact / crash handling
        acts = np.clip(acts, -1, 1)
        pos, nrm, rad = gen_tracks(1, np.random.default_rng(9), 5, 0.5)
        cls.gates = [{"pos": pos[0, i].tolist(), "normal": nrm[0, i].tolist()} for i in range(5)]
        cls.acts, cls.radius = acts, float(rad[0])
        cls.p0, cls.rpy = [1.0, -2.0, 6.0], [0.1, -0.2, 0.7]
        wind = [1.5, -0.5, 0.2]
        pol_rng = np.random.default_rng(5)
        layers = [(pol_rng.normal(0, 0.4, (16, 23)), pol_rng.normal(0, 0.1, 16)), (pol_rng.normal(0, 0.4, (4, 16)), pol_rng.normal(0, 0.3, 4))]
        cls.policy = NumpyPolicy(layers)
        cls.pol_obs = pol_rng.normal(0, 1, (20, 23))
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "in.json"
            f.write_text(json.dumps({"acts": acts.tolist(), "wind": wind, "p0": cls.p0, "rpy": cls.rpy, "thr0": 0.25,
                                     "gates": cls.gates, "radius": cls.radius, "policy": cls.policy.to_json(),
                                     "policy_obs": cls.pol_obs.tolist()}))
            out = subprocess.run([NODE, str(ROOT / "tests" / "fpv_golden.js"), str(f)], capture_output=True, text=True, check=True)
        cls.js = json.loads(out.stdout)
        # Python run
        S = dyn.QuadState(1)
        S.set(0, cls.p0, [0, 0, 0], dyn.quat_from_euler(*[np.array([x]) for x in cls.rpy])[0], thr=0.25)
        env_gp = np.array([[g["pos"] for g in cls.gates]]); env_gn = np.array([[g["normal"] for g in cls.gates]])
        cls.py_states, cls.py_crash, cls.py_obs = [], [], []
        prev, idx = np.array([[0, 0, 0, -0.5]]), 0
        for a in acts:
            o = observe(S.p, S.v, S.q, S.w, env_gp, env_gn, np.array([min(idx, 5)]), prev)
            S_prev = S.p.copy()
            cr = dyn.step(S, a[None], np.array(wind))
            c, nn = env_gp[0, min(idx, 4)], env_gn[0, min(idx, 4)]
            s0, s1 = (S_prev[0] - c) @ nn, (S.p[0] - c) @ nn
            if idx < 5 and s0 < 0 <= s1:
                pc = S_prev[0] + (S.p[0] - S_prev[0]) * (s0 / (s0 - s1))
                if np.linalg.norm(pc - c) <= cls.radius:
                    idx += 1
            prev = a[None]
            cls.py_states.append(np.concatenate([S.p[0], S.v[0], S.q[0], S.w[0], S.thr]))
            cls.py_crash.append(bool(cr[0])); cls.py_obs.append(o[0])

    def test_trajectory_matches(self):
        np.testing.assert_allclose(np.array(self.js["states"]), np.array(self.py_states), atol=1e-7, rtol=1e-7)

    def test_crash_flags_match(self):
        self.assertEqual(self.js["crashed"], self.py_crash)
        self.assertTrue(any(self.py_crash), "scenario should include a ground crash")

    def test_observations_match(self):
        np.testing.assert_allclose(np.array(self.js["obs"]), np.array(self.py_obs), atol=1e-7)

    def test_policy_matches(self):
        np.testing.assert_allclose(np.array(self.js["policy"]), self.policy(self.pol_obs), atol=1e-6)


class DatasetTests(unittest.TestCase):
    def test_logged_flight_reproduces_observations(self):
        """Rebuilding observations from a flight log must give exactly what the env produced."""
        env = VecEnv(1, seed=11, auto_reset=False, ground_start=0.0)
        rng = np.random.default_rng(0)
        cols = {c: [] for c in COLS}
        obs_true = []
        t = 0.0
        for k in range(200):
            a = np.clip(np.array([[0.2 * np.sin(k / 9), 0.3, 0.1 * np.cos(k / 7), dyn.HOVER_STICK + 0.1]]) + rng.normal(0, 0.05, (1, 4)), -1, 1)
            S = env.S
            obs_true.append(env.obs()[0].copy())
            row = dict(t=t, sr=a[0, 0], sp=a[0, 1], sy=a[0, 2], st=a[0, 3], ar=a[0, 0], ap=a[0, 1], ay=a[0, 2], at=a[0, 3],
                       px=S.p[0, 0], py=S.p[0, 1], pz=S.p[0, 2], vx=S.v[0, 0], vy=S.v[0, 1], vz=S.v[0, 2],
                       qw=S.q[0, 0], qx=S.q[0, 1], qy=S.q[0, 2], qz=S.q[0, 3], wx=S.w[0, 0], wy=S.w[0, 1], wz=S.w[0, 2],
                       thr=S.thr[0], gate=env.idx[0], windx=0, windy=0, windz=0, armed=1)
            for c in COLS:
                cols[c].append(float(row[c]))
            env.step(a)
            t += 0.02
        track = {"gates": [{"pos": env.gpos[0, i].tolist(), "normal": env.gnrm[0, i].tolist()} for i in range(env.G)]}
        # hover-stick initial action differs from the env's reset action only for ground starts: ground_start=0 here
        x, y = to_pairs({"meta": {"track": track}, "cols": {k: np.array(v) for k, v in cols.items()}})
        self.assertEqual(x.shape, (200, 23))
        np.testing.assert_allclose(x[1:], np.array(obs_true)[1:], atol=1e-9)
        np.testing.assert_allclose(x[0, :19], np.array(obs_true)[0, :19], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
