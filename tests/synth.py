"""Synthetic 'room' footage generator: textured walls/floor rendered from a moving camera.

Gives real 3D structure so COLMAP can reconstruct it (used by tests and end-to-end checks).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _texture(seed: int, size: int = 1024) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.float32)
    for scale, amp in ((8, 1.0), (24, 0.8), (64, 0.6), (160, 0.4)):
        n = rng.random((scale, scale, 3)).astype(np.float32)
        img += amp * cv2.resize(n, (size, size), interpolation=cv2.INTER_CUBIC)
    img = (255 * (img - img.min()) / (img.max() - img.min())).astype(np.uint8)
    for _ in range(220):  # high-contrast blobs/lines = easy SIFT features
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        p = tuple(int(x) for x in rng.integers(0, size, 2))
        if rng.random() < .5:
            cv2.circle(img, p, int(rng.integers(4, 30)), c, -1)
        else:
            q = tuple(int(x) for x in rng.integers(0, size, 2))
            cv2.line(img, p, q, c, int(rng.integers(1, 5)))
    return img


# Each plane: 4 world corners (TL, TR, BR, BL) of a 4m x 3m room (x right, y down, z forward)
def _planes():
    X0, X1, Y0, Y1, Z0, Z1 = -2.0, 2.0, -1.5, 1.5, 0.0, 6.0
    return [
        [(X0, Y0, Z1), (X1, Y0, Z1), (X1, Y1, Z1), (X0, Y1, Z1)],   # back wall
        [(X0, Y0, Z0), (X0, Y0, Z1), (X0, Y1, Z1), (X0, Y1, Z0)],   # left wall
        [(X1, Y0, Z1), (X1, Y0, Z0), (X1, Y1, Z0), (X1, Y1, Z1)],   # right wall
        [(X0, Y1, Z1), (X1, Y1, Z1), (X1, Y1, Z0), (X0, Y1, Z0)],   # floor
        [(X0, Y0, Z0), (X1, Y0, Z0), (X1, Y0, Z1), (X0, Y0, Z1)],   # ceiling
    ]


def render_video(path: str | Path, *, frames: int = 90, size=(640, 480), fps: int = 30,
                 seed: int = 1) -> Path:
    path = Path(path)
    w, h = size
    f = 0.9 * w
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float64)
    planes = _planes()
    tex = [_texture(seed + i) for i in range(len(planes))]
    ts = tex[0].shape[0]
    tcorners = np.float32([[0, 0], [ts, 0], [ts, ts], [0, ts]])
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not vw.isOpened():
        raise RuntimeError("cannot open VideoWriter")
    for i in range(frames):
        u = i / max(1, frames - 1)
        cam = np.array([1.2 * np.sin(2 * np.pi * u * 0.75), 0.15 * np.sin(4 * np.pi * u), 0.4 + 2.2 * u])
        yaw = 0.35 * np.sin(2 * np.pi * u * 0.75)
        R = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])  # cam->world
        canvas = np.full((h, w, 3), 20, np.uint8)
        order = []
        for k, quad in enumerate(planes):
            pts = np.array(quad, np.float64)
            pc = (R.T @ (pts - cam).T).T
            order.append((pc[:, 2].mean(), k, pc))
        for _, k, pc in sorted(order, key=lambda o: -o[0]):  # far to near
            # clip to z>near by dropping planes entirely behind; partially clipped planes are skipped
            if (pc[:, 2] < 0.15).any():
                continue
            uv = (K @ pc.T).T
            uv = (uv[:, :2] / uv[:, 2:3]).astype(np.float32)
            H = cv2.getPerspectiveTransform(tcorners, uv)
            warped = cv2.warpPerspective(tex[k], H, (w, h), flags=cv2.INTER_LINEAR)
            mask = cv2.warpPerspective(np.full((ts, ts), 255, np.uint8), H, (w, h))
            canvas[mask > 127] = warped[mask > 127]
        vw.write(canvas)
    vw.release()
    return path


def render_static_video(path: str | Path, frames: int = 40, size=(320, 240)) -> Path:
    """Camera does not move: all frames identical -> everything is a duplicate."""
    path = Path(path)
    img = _texture(7, 512)
    img = cv2.resize(img, size)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    for _ in range(frames):
        vw.write(img)
    vw.release()
    return path
