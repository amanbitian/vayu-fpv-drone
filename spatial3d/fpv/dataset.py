"""Turn recorded flights (flights.py) into (observation, action) pairs for imitation learning."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dynamics import HOVER_STICK
from .env import observe

COLS = ["t", "sr", "sp", "sy", "st", "ar", "ap", "ay", "at", "px", "py", "pz", "vx", "vy", "vz",
        "qw", "qx", "qy", "qz", "wx", "wy", "wz", "thr", "gate", "windx", "windy", "windz", "armed"]


def load_flight(flight_dir: Path) -> dict:
    meta = json.loads((flight_dir / "meta.json").read_text(encoding="utf-8"))
    log = json.loads((flight_dir / "log.json").read_text(encoding="utf-8"))
    return {"meta": meta, "cols": {k: np.asarray(v, float) for k, v in log["cols"].items()}}


def to_pairs(flight: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rows where the quad was armed. Observation uses the state *before* the logged action was applied."""
    c, track = flight["cols"], flight["meta"]["track"]
    if not track.get("gates") or str(flight["meta"].get("source", "")).startswith("liftoff"):
        # Liftoff flights have no gate course and different physics: analysis data, not imitation data
        return np.zeros((0, 23)), np.zeros((0, 4))
    keep = c["armed"] > 0.5
    if keep.sum() < 10:
        return np.zeros((0, 23)), np.zeros((0, 4))
    p = np.stack([c["px"], c["py"], c["pz"]], 1)[keep]
    v = np.stack([c["vx"], c["vy"], c["vz"]], 1)[keep]
    q = np.stack([c["qw"], c["qx"], c["qy"], c["qz"]], 1)[keep]
    w = np.stack([c["wx"], c["wy"], c["wz"]], 1)[keep]
    act = np.stack([c["ar"], c["ap"], c["ay"], c["at"]], 1)[keep]
    idx = c["gate"][keep].astype(int)
    n = len(p)
    gpos = np.tile(np.array([g["pos"] for g in track["gates"]])[None], (n, 1, 1))
    gnrm = np.tile(np.array([g["normal"] for g in track["gates"]])[None], (n, 1, 1))
    prev = np.vstack([[0.0, 0.0, 0.0, HOVER_STICK], act[:-1]])
    return observe(p, v, q, w, gpos, gnrm, idx, prev), np.clip(act, -1, 1)


def build(flights_root: Path, ids: list[str], min_rows: int = 100) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    X, Y, used = [], [], []
    for fid in ids:
        d = flights_root / fid
        if not (d / "log.json").is_file():
            continue
        f = load_flight(d)
        x, y = to_pairs(f)
        if len(x) < min_rows:
            continue
        X.append(x); Y.append(y)
        used.append({"id": fid, "rows": int(len(x)), "gates": int(f["meta"].get("summary", {}).get("gates", 0))})
    if not X:
        return np.zeros((0, 23)), np.zeros((0, 4)), []
    return np.vstack(X), np.vstack(Y), used
