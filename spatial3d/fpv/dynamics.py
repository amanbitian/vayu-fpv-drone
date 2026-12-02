"""Batched rate-mode quadrotor dynamics (z-up world; body x forward, y left, z up).

The browser simulator (static/fpvcore.js) implements exactly the same equations; tests/test_fpv.py
runs both on identical inputs and compares the trajectories. All constants live in spec.json.

Stick conventions (action in [-1, 1]^4 = roll, pitch, yaw, throttle):
  roll  +1 -> rotate about +x (roll right)      pitch +1 -> rotate about +y (nose down, fly forward)
  yaw   +1 -> rotate about -z (turn right)      throttle -1..1 -> motor command 0..1
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SPEC = json.loads(Path(__file__).with_name("spec.json").read_text(encoding="utf-8"))
G = SPEC["g"]
DT = SPEC["dt"]
HOVER_STICK = 2.0 / SPEC["twr"] - 1.0          # throttle stick that exactly cancels gravity when upright


def curve(x: np.ndarray, e: float = SPEC["expo"]) -> np.ndarray:
    return (1.0 - e) * x + e * x ** 3


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - w * z); R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y); R[..., 2, 1] = 2 * (y * z + w * x); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def quat_from_euler(roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Intrinsic z-y-x (yaw, pitch about +y, roll about +x)."""
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], axis=-1)


def yaw_of(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class QuadState:
    """N independent quadrotors."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.p = np.zeros((n, 3)); self.v = np.zeros((n, 3)); self.w = np.zeros((n, 3))
        self.q = np.zeros((n, 4)); self.q[:, 0] = 1.0
        self.thr = np.zeros(n)
        self.gust = np.zeros((n, 3))

    def set(self, idx, p, v, q, w=None, thr=None) -> None:
        self.p[idx] = p; self.v[idx] = v; self.q[idx] = q
        self.w[idx] = 0.0 if w is None else w
        self.thr[idx] = 0.0 if thr is None else thr
        self.gust[idx] = 0.0


def step(S: QuadState, act: np.ndarray, wind: np.ndarray | float = 0.0, armed: np.ndarray | None = None,
         spec: dict = SPEC) -> np.ndarray:
    """Advance one dt. Returns bool[N]: ground crash this step."""
    dt, g = spec["dt"], spec["g"]
    a = np.clip(act, -1.0, 1.0)
    mr = spec["max_rate"]
    cmd = np.empty((S.n, 3))
    cmd[:, 0] = mr[0] * curve(a[:, 0], spec["expo"])
    cmd[:, 1] = mr[1] * curve(a[:, 1], spec["expo"])
    cmd[:, 2] = -mr[2] * curve(a[:, 2], spec["expo"])
    thr_cmd = np.clip((a[:, 3] + 1.0) * 0.5, 0.0, 1.0)
    if armed is not None:
        cmd = cmd * armed[:, None]
        thr_cmd = thr_cmd * armed
    S.w += (cmd - S.w) * (1.0 - np.exp(-dt / spec["tau_rate"]))
    S.thr += (thr_cmd - S.thr) * (1.0 - np.exp(-dt / spec["tau_thrust"]))

    R = quat_to_rot(S.q)
    acc = R[:, :, 2] * (S.thr * spec["twr"] * g)[:, None] - spec["drag"] * (S.v - wind)
    acc[:, 2] -= g
    S.v += acc * dt
    S.p += S.v * dt

    n = np.linalg.norm(S.w, axis=1)
    half = 0.5 * dt
    k = np.where(n < 1e-9, half, np.sin(n * half) / np.maximum(n, 1e-12))
    dq = np.concatenate([np.cos(n * half)[:, None], S.w * k[:, None]], axis=1)
    S.q = quat_mul(S.q, dq)
    S.q /= np.linalg.norm(S.q, axis=1, keepdims=True)

    # ground contact
    crashed = np.zeros(S.n, dtype=bool)
    hit = S.p[:, 2] <= 0.0
    if hit.any():
        up_z = 1.0 - 2.0 * (S.q[:, 1] ** 2 + S.q[:, 2] ** 2)
        speed = np.linalg.norm(S.v, axis=1)
        crashed = hit & ((speed > spec["ground"]["crash_speed"]) | (up_z < spec["ground"]["min_up"]))
        rest = hit & ~crashed
        S.p[hit, 2] = 0.0
        S.v[hit, 2] = np.maximum(S.v[hit, 2], 0.0)
        S.v[rest, 0:2] *= spec["ground"]["friction"]
        if rest.any():                                   # a resting quad sits level (yaw preserved)
            yaw = yaw_of(S.q[rest])
            S.q[rest] = quat_from_euler(np.zeros_like(yaw), np.zeros_like(yaw), yaw)
            S.w[rest, 0:2] = 0.0
    return crashed


def update_gust(S: QuadState, sigma, rng: np.random.Generator, spec: dict = SPEC) -> None:
    """Ornstein-Uhlenbeck wind gusts (std sigma m/s, correlation time spec['gust_tau'])."""
    s = np.asarray(sigma, dtype=float)
    if np.all(s == 0):
        return
    tau, dt = spec["gust_tau"], spec["dt"]
    S.gust += -S.gust / tau * dt + (s if s.ndim == 0 else s[:, None]) * np.sqrt(2 * dt / tau) * rng.standard_normal(S.gust.shape)
