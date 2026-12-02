"""Random gate courses (vectorised) used by the simulator API and the RL environment."""
from __future__ import annotations

import numpy as np

from .dynamics import SPEC


def gen_tracks(n: int, rng: np.random.Generator, n_gates: int = 6, difficulty: float = 1.0,
               radius: float | None = None):
    """Point-to-point courses. Returns pos[n,G,3], normal[n,G,3], radius[n]."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    spacing_hi = 5.0 + 4.0 * d
    turn = np.radians(20.0 + 40.0 * d)
    r = np.full(n, radius if radius is not None else 1.7 - 0.6 * d)
    heading = rng.uniform(0, 2 * np.pi, n)
    p = np.zeros((n, 3))
    p[:, 2] = rng.uniform(1.0, 2.0, n)
    pos = np.empty((n, n_gates, 3))
    for k in range(n_gates):
        if k > 0:
            heading = heading + rng.uniform(-turn, turn, n)
            step = rng.uniform(4.5, spacing_hi, n)
        else:
            step = rng.uniform(4.0, 6.0, n)
        p = p + np.stack([np.cos(heading) * step, np.sin(heading) * step, np.zeros(n)], axis=1)
        p[:, 2] = np.clip(p[:, 2] + rng.uniform(-0.8, 0.8, n) * (0.4 + 0.6 * d), 0.9, 3.0)
        pos[:, k] = p
    nrm = np.empty_like(pos)
    nrm[:, 1:-1] = pos[:, 2:] - pos[:, :-2]
    nrm[:, 0] = pos[:, 1] - pos[:, 0]
    nrm[:, -1] = pos[:, -1] - pos[:, -2]
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    return pos, nrm, r


def start_pose(pos: np.ndarray, nrm: np.ndarray):
    """Nominal take-off pose: on the ground 5 m before gate 0, facing it."""
    start = np.array(pos[..., 0, :] - nrm[..., 0, :] * 5.0)
    start[..., 2] = 0.0
    yaw = np.arctan2(nrm[..., 0, 1], nrm[..., 0, 0])
    return start, yaw


def gen_obstacles(pos: np.ndarray, rng: np.random.Generator, k: int) -> np.ndarray:
    """Tall pylons placed beside the course (never on a gate). Returns [k,2,3] (min,max) boxes."""
    boxes = []
    G = len(pos)
    tries = 0
    while len(boxes) < k and tries < 300:
        tries += 1
        s = int(rng.integers(0, G - 1))
        t = rng.uniform(0.2, 0.8)
        c = pos[s] * (1 - t) + pos[s + 1] * t
        ang = rng.uniform(0, 2 * np.pi)
        off = rng.uniform(2.6, 4.5)
        c = c + np.array([np.cos(ang) * off, np.sin(ang) * off, 0.0])
        if np.min(np.linalg.norm(pos[:, :2] - c[:2], axis=1)) < 2.6:
            continue
        w = rng.uniform(0.25, 0.5)
        boxes.append([[c[0] - w, c[1] - w, 0.0], [c[0] + w, c[1] + w, rng.uniform(2.5, 5.0)]])
    return np.array(boxes).reshape(-1, 2, 3)


def track_json(seed: int, n_gates: int = 6, difficulty: float = 1.0, obstacles: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    pos, nrm, r = gen_tracks(1, rng, n_gates, difficulty)
    start, yaw = start_pose(pos[0], nrm[0])
    obs = gen_obstacles(pos[0], rng, obstacles) if obstacles else np.zeros((0, 2, 3))
    rd = lambda a, k: [round(float(x), k) for x in a]
    return {"seed": seed, "n_gates": n_gates, "difficulty": difficulty, "radius": round(float(r[0]), 3),
            "gates": [{"pos": rd(pos[0, i], 4), "normal": rd(nrm[0, i], 5)} for i in range(n_gates)],
            "obstacles": [{"min": rd(b[0], 4), "max": rd(b[1], 4)} for b in obs],
            "start": {"pos": rd(start, 4), "yaw": round(float(yaw), 5)},
            "spec_version": SPEC["version"]}
