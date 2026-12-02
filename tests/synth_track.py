"""Synthetic target-tracking scene with exact ground truth.

A textured target of known size S flies at known camera-relative position P(t)=(X,Y,Z), closing
on the camera, over a background that pans and rolls (simulated ego-rotation).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

F_PX = 500.0
SIZE_M = 3.0


def truth(t: float):
    """Camera-frame position (X right, Y down, Z forward) and its time derivative."""
    X, Y, Z = 4 + 1.5 * t, -4 + 0.6 * t, 120 - 10.0 * t
    return np.array([X, Y, Z]), np.array([1.5, 0.6, -10.0])


def truth_metrics(t: float) -> dict:
    P, V = truth(t)
    X, Y, Z = P
    R = SIZE_M * F_PX / (SIZE_M * F_PX / Z)  # == Z (range along optical axis)
    # image-plane angular rates -> tangential velocity at range R
    wx = (V[0] * Z - X * V[2]) / Z ** 2
    wy = (V[1] * Z - Y * V[2]) / Z ** 2
    return {"rng": R, "cls": -V[2], "hz": wx * R, "vs": -wy * R, "ttc": Z / -V[2],
            "px": F_PX * X / Z, "py": F_PX * Y / Z}


def render(path: str | Path, dur: float = 8.0, fps: int = 30, size=(640, 480), seed: int = 3):
    path = Path(path)
    w, h = size
    rng = np.random.default_rng(seed)
    bg = np.zeros((1800, 2400, 3), np.float32)
    for sc, a in ((10, 1.0), (30, 0.8), (90, 0.6), (240, 0.4)):
        n = rng.random((1800 // sc + 2, 2400 // sc + 2, 3)).astype(np.float32)
        bg += a * cv2.resize(n, (2400, 1800), interpolation=cv2.INTER_CUBIC)
    bg = (255 * (bg - bg.min()) / (bg.max() - bg.min()) * 0.8).astype(np.uint8)
    for _ in range(500):
        cv2.circle(bg, (int(rng.integers(0, 2400)), int(rng.integers(0, 1800))), int(rng.integers(3, 14)),
                   tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    tgt = (rng.random((8, 8, 3)) * 255).astype(np.uint8)
    tgt = cv2.resize(tgt, (64, 64), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(tgt, (0, 0), (63, 63), (255, 255, 255), 5)
    cv2.line(tgt, (0, 0), (63, 63), (0, 0, 0), 5)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(int(dur * fps)):
        t = i / fps
        ang = 2.0 * np.sin(1.0 * t)
        shift = (60 * np.sin(0.8 * t), 25 * np.sin(1.3 * t))
        M = cv2.getRotationMatrix2D((1200, 900), ang, 1.0)
        M[:, 2] += (-1200 + w / 2 + shift[0], -900 + h / 2 + shift[1])
        frame = cv2.warpAffine(bg, M, (w, h), flags=cv2.INTER_LINEAR)
        P, _ = truth(t)
        s = SIZE_M * F_PX / P[2]
        # target image position = pure projection, then the same camera rotation/pan as the background
        p = np.array([F_PX * P[0] / P[2] + w / 2, F_PX * P[1] / P[2] + h / 2])
        # camera "rotation" acts on image about the same centre as the background transform
        c0 = np.array([w / 2, h / 2])
        R2 = cv2.getRotationMatrix2D((float(c0[0]), float(c0[1])), ang, 1.0)
        pc = R2[:, :2] @ p + R2[:, 2] + np.array(shift)
        sz = max(4, int(round(s)))
        patch = cv2.resize(tgt, (sz, sz), interpolation=cv2.INTER_AREA)
        x0, y0 = int(round(pc[0] - sz / 2)), int(round(pc[1] - sz / 2))
        if 0 <= x0 and 0 <= y0 and x0 + sz <= w and y0 + sz <= h:
            frame[y0:y0 + sz, x0:x0 + sz] = patch
        frame = cv2.GaussianBlur(frame, (3, 3), 0.6)
        noise = rng.normal(0, 2.0, frame.shape)
        vw.write(np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8))
    vw.release()
    return path


def initial_box(size=(640, 480)):
    """Normalised (x,y,w,h) of the target in frame 0 (before camera pan, which is 0 at t=0)."""
    w, h = size
    m = truth_metrics(0.0)
    s = SIZE_M * F_PX / truth(0.0)[0][2]
    return ((m["px"] + w / 2 - s / 2) / w, (m["py"] + h / 2 - s / 2) / h, s / w, s / h)
