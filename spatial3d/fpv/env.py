"""Vectorised gate-racing environment (Gym-style API, numpy only) and the shared observation function."""
from __future__ import annotations

import numpy as np

from . import dynamics as dyn
from .dynamics import DT, HOVER_STICK, SPEC, QuadState
from .track import gen_obstacles, gen_tracks

OBS_DIM, ACT_DIM = SPEC["obs_dim"], SPEC["act_dim"]


def observe(p, v, q, w, gpos, gnrm, idx, prev_act) -> np.ndarray:
    """Observation for N quads. gpos/gnrm: [N,G,3]; idx: [N] current gate (clipped to G-1).
    Mirrored 1:1 by FPVCore.observe() in static/fpvcore.js."""
    n = len(p)
    G = gpos.shape[1]
    ar = np.arange(n)
    i0 = np.minimum(idx, G - 1)
    c0, n0 = gpos[ar, i0], gnrm[ar, i0]
    i1 = np.minimum(idx + 1, G - 1)
    c1 = np.where((idx + 1 < G)[:, None], gpos[ar, i1], c0 + n0 * 6.0)
    R = dyn.quat_to_rot(q)
    body = lambda x: np.einsum("nji,nj->ni", R, x)          # world -> body
    ez = np.zeros((n, 3)); ez[:, 2] = 1.0
    o = np.empty((n, OBS_DIM))
    o[:, 0:3] = body(v) / 10.0
    o[:, 3:6] = w / 8.0
    o[:, 6:9] = body(ez)
    o[:, 9:12] = np.clip(body(c0 - p) / 10.0, -3.0, 3.0)
    o[:, 12:15] = body(n0)
    o[:, 15:18] = np.clip(body(c1 - p) / 10.0, -3.0, 3.0)
    o[:, 18] = p[:, 2] / 5.0
    o[:, 19:23] = prev_act
    return o


class VecEnv:
    """N parallel gate-racing quads with automatic reset.

    reward = 3*progress_to_gate + 8*gate_passed + 10*course_complete - 10*crash - 0.005 - 0.01*|da|^2
    """

    def __init__(self, n: int, seed: int = 0, n_gates: int = 6, difficulty: float = 1.0,
                 wind_sigma: float = 0.0, wind_base: float = 0.0, obstacles: int = 0,
                 max_steps: int = 900, ground_start: float = 0.3, auto_reset: bool = True) -> None:
        self.n, self.G = n, n_gates
        self.rng = np.random.default_rng(seed)
        self.difficulty, self.wind_sigma, self.wind_base = difficulty, wind_sigma, wind_base
        self.n_obst, self.max_steps, self.ground_start, self.auto_reset = obstacles, max_steps, ground_start, auto_reset
        self.S = QuadState(n)
        self.gpos = np.zeros((n, n_gates, 3)); self.gnrm = np.zeros((n, n_gates, 3)); self.rad = np.ones(n)
        self.obst = np.zeros((n, max(obstacles, 1), 2, 3)); self.obst[:] = np.array([[1e9] * 3, [1e9 + 1] * 3])
        self.wind = np.zeros((n, 3))
        self.idx = np.zeros(n, dtype=int); self.t = np.zeros(n, dtype=int)
        self.prev_act = np.zeros((n, ACT_DIM)); self.prev_dist = np.zeros(n)
        self.ep_ret = np.zeros(n); self.ep_gates = np.zeros(n, dtype=int)
        self.start = np.zeros((n, 3))
        self.reset_idx(np.arange(n))

    # ------------------------------------------------------------------ reset
    def reset_idx(self, ids: np.ndarray, tracks=None) -> None:
        if len(ids) == 0:
            return
        k = len(ids)
        rng = self.rng
        pos, nrm, rad = tracks if tracks is not None else gen_tracks(k, rng, self.G, self.difficulty)
        self.gpos[ids], self.gnrm[ids], self.rad[ids] = pos, nrm, rad
        if self.n_obst:
            for j, i in enumerate(ids):
                b = gen_obstacles(pos[j], rng, self.n_obst)
                self.obst[i] = np.array([[1e9] * 3, [1e9 + 1] * 3])
                self.obst[i, :len(b)] = b
        # spawn 3-6 m before gate 0, yaw within +-0.8 rad of the gate bearing
        back = rng.uniform(3.0, 6.0, k)
        lat = rng.uniform(-1.0, 1.0, k)
        n0 = nrm[:, 0]
        side = np.stack([-n0[:, 1], n0[:, 0], np.zeros(k)], axis=1)
        p = pos[:, 0] - n0 * back[:, None] + side * lat[:, None]
        ground = rng.random(k) < self.ground_start
        p[:, 2] = np.where(ground, 0.0, rng.uniform(0.6, 2.5, k))
        yaw = np.arctan2(n0[:, 1], n0[:, 0]) + rng.uniform(-0.8, 0.8, k)
        air = ~ground
        roll = rng.uniform(-0.2, 0.2, k) * air
        pitch = rng.uniform(-0.2, 0.2, k) * air
        q = dyn.quat_from_euler(roll, pitch, yaw)
        v = rng.normal(0, 0.5, (k, 3)) * air[:, None]
        thr = np.where(air, 0.25, 0.0)
        self.S.set(ids, p, v, q, thr=thr)
        self.start[ids] = p
        base = np.zeros((k, 3))
        if self.wind_base:
            a = rng.uniform(0, 2 * np.pi, k)
            base = np.stack([np.cos(a), np.sin(a), np.zeros(k)], axis=1) * self.wind_base * rng.uniform(0.3, 1.0, (k, 1))
        self.wind[ids] = base
        self.idx[ids] = 0; self.t[ids] = 0
        pa = np.zeros((k, ACT_DIM)); pa[:, 3] = np.where(air, HOVER_STICK, -1.0)
        self.prev_act[ids] = pa
        self.prev_dist[ids] = np.linalg.norm(pos[:, 0] - p, axis=1)
        self.ep_ret[ids] = 0.0; self.ep_gates[ids] = 0

    def obs(self) -> np.ndarray:
        S = self.S
        return observe(S.p, S.v, S.q, S.w, self.gpos, self.gnrm, self.idx, self.prev_act)

    # ------------------------------------------------------------------- step
    def step(self, act: np.ndarray):
        act = np.clip(np.asarray(act, dtype=float), -1.0, 1.0)
        S, ar = self.S, np.arange(self.n)
        p_prev = S.p.copy()
        dyn.update_gust(S, self.wind_sigma, self.rng)
        crashed = dyn.step(S, act, self.wind + S.gust)
        self.t += 1

        # gate crossing for the current gate
        G = self.G
        alive_gate = self.idx < G
        gi = np.minimum(self.idx, G - 1)
        c, nr = self.gpos[ar, gi], self.gnrm[ar, gi]
        s0 = np.einsum("ij,ij->i", p_prev - c, nr)
        s1 = np.einsum("ij,ij->i", S.p - c, nr)
        cross = alive_gate & (s0 < 0) & (s1 >= 0)
        tt = np.where(cross, s0 / np.where(s0 == s1, 1.0, s0 - s1), 0.0)
        pc = p_prev + (S.p - p_prev) * tt[:, None]
        passed = cross & (np.linalg.norm(pc - c, axis=1) <= self.rad)

        # obstacle collisions (axis-aligned boxes, inflated by the drone radius)
        if self.n_obst:
            m = SPEC["obstacle_margin"]
            lo, hi = self.obst[:, :, 0] - m, self.obst[:, :, 1] + m
            inside = np.all((S.p[:, None, :] >= lo) & (S.p[:, None, :] <= hi), axis=2).any(axis=1)
            crashed = crashed | inside

        self.idx = self.idx + passed
        self.ep_gates = self.ep_gates + passed
        complete = self.idx >= G
        gi2 = np.minimum(self.idx, G - 1)
        dist = np.linalg.norm(self.gpos[ar, gi2] - S.p, axis=1)
        progress = np.where(passed, 0.0, self.prev_dist - dist)
        self.prev_dist = np.where(complete, dist, dist)
        da = act - self.prev_act
        r = (3.0 * progress + 8.0 * passed + 10.0 * complete - 10.0 * crashed - 0.005
             - 0.01 * np.einsum("ij,ij->i", da, da))
        far = (np.linalg.norm(S.p[:, :2] - self.start[:, :2], axis=1) > 80.0) | (S.p[:, 2] > 30.0)
        timeout = self.t >= self.max_steps
        done = crashed | complete | far | timeout
        r = r - 5.0 * (far & ~crashed)
        self.prev_act = act
        self.ep_ret += r
        info = {"crashed": crashed, "complete": complete, "timeout": timeout & ~crashed & ~complete,
                "gates": self.ep_gates.copy(), "ret": self.ep_ret.copy(), "t": self.t.copy(), "passed": passed}
        if self.auto_reset and done.any():
            self.reset_idx(np.nonzero(done)[0])
        return self.obs(), r, done, info
