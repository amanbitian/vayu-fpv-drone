"""Disk store for recorded simulator flights: video feed, stick inputs, vehicle state and environment."""
from __future__ import annotations

import csv
import io
import json
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from .fpv.dataset import COLS

MAX_LOG_BYTES = 300 * 1024 ** 2
MAX_VIDEO_BYTES = 2 * 1024 ** 3
MAX_ROWS = 400_000
VIDEO_EXT = {".webm", ".mp4", ".mkv"}


class FlightError(ValueError):
    pass


def _num(x, default=0.0):
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


class FlightStore:
    def __init__(self, data_dir: Path) -> None:
        self.dir = Path(data_dir) / "flights"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def flight_dir(self, fid: str) -> Path:
        if not fid.isalnum():
            raise KeyError(fid)
        return self.dir / fid

    # ------------------------------------------------------------------ create
    @staticmethod
    def validate(meta: dict, log: dict) -> tuple[dict, dict]:
        if not isinstance(meta, dict):
            raise FlightError("meta must be a JSON object.")
        if not isinstance(log, dict):
            raise FlightError("The flight log must be a JSON object with a 'cols' object (got a "
                              f"{type(log).__name__}).")
        cols = log.get("cols")
        if not isinstance(cols, dict):
            raise FlightError("Log must contain a 'cols' object.")
        missing = [c for c in COLS if c not in cols]
        if missing:
            raise FlightError("Log is missing columns: " + ", ".join(missing))
        n = len(cols["t"])
        if n < 10:
            raise FlightError("Flight is too short (fewer than 10 samples).")
        if n > MAX_ROWS:
            raise FlightError("Flight log is too long.")
        clean = {}
        for c in COLS:
            arr = cols[c]
            if not isinstance(arr, list) or len(arr) != n:
                raise FlightError(f"Column '{c}' has the wrong length.")
            try:
                a = np.asarray(arr, dtype=float)
            except (TypeError, ValueError):
                raise FlightError(f"Column '{c}' must contain only numbers.")
            if a.ndim != 1:
                raise FlightError(f"Column '{c}' must be a flat list of numbers.")
            if not np.all(np.isfinite(a)):
                raise FlightError(f"Column '{c}' contains non-finite values.")
            clean[c] = a.round(5).tolist()
        t = np.asarray(clean["t"])
        if np.any(np.diff(t) < 0) or t[-1] <= t[0]:
            raise FlightError("Timestamps ('t') must be in increasing order and span more than 0 s.")
        for k in ("events",):
            if k in meta and not isinstance(meta[k], list):
                raise FlightError(f"meta.{k} must be a list.")
        if "summary" in meta and not isinstance(meta["summary"], dict):
            raise FlightError("meta.summary must be an object.")
        tr = meta.get("track")
        external = str(meta.get("source", "")).startswith("liftoff")      # no gate course in Liftoff data
        if not isinstance(tr, dict) or not isinstance(tr.get("gates"), list) or (not tr["gates"] and not external):
            raise FlightError("Meta must include the track (gates).")
        for g in tr["gates"]:
            try:
                ok = isinstance(g, dict) and all(len(g[k]) == 3 and all(np.isfinite(float(x)) for x in g[k])
                                                 for k in ("pos", "normal"))
            except (KeyError, TypeError, ValueError):
                ok = False
            if not ok:
                raise FlightError("Malformed gate: each gate needs numeric 'pos' and 'normal' of length 3.")
        return meta, {"cols": clean, "dt": _num(log.get("dt"), 0.02)}

    @staticmethod
    def summarize(cols: dict, meta: dict) -> dict:
        p = np.stack([cols["px"], cols["py"], cols["pz"]], 1)
        v = np.stack([cols["vx"], cols["vy"], cols["vz"]], 1)
        armed = np.asarray(cols["armed"]) > 0.5
        sp = np.linalg.norm(v, axis=1)
        s = meta.get("summary", {}) if isinstance(meta.get("summary"), dict) else {}
        t = np.asarray(cols["t"], float)
        dt = np.diff(t, append=t[-1])
        step = np.linalg.norm(np.diff(p, axis=0), axis=1)
        real = step / np.maximum(np.diff(t), 1e-4) < 80.0             # ignore respawn teleports
        return {
            "duration_s": round(float(t[-1] - t[0]), 2), "rows": len(t),
            "armed_s": round(float(np.sum(dt * armed)), 2),
            "max_speed_mps": round(float(sp.max()), 2), "max_alt_m": round(float(p[:, 2].max()), 2),
            "path_m": round(float(step[real].sum()), 1),
            # the log's gate column is the index *before* each step, so the final pass only shows in the
            # client-reported total; take whichever is larger but never more than the course has
            "gates": int(min(len(meta["track"]["gates"]),
                             max(max(cols["gate"]), int(_num(s.get("gates"), 0))))),
            "gates_total": len(meta["track"]["gates"]),
            "crashed": bool(s.get("crashed", False)), "complete": bool(s.get("complete", False)),
        }

    def create(self, meta: dict, log: dict, video: bytes | None = None, video_ext: str = ".webm",
               video_path: Path | None = None, raw: dict | None = None) -> dict:
        """`video` (bytes) or `video_path` (a file to move in, e.g. a screen capture) is optional;
        `raw` keeps source-specific data (e.g. every Liftoff telemetry field) next to the log."""
        meta, log = self.validate(meta, log)
        cid = str(meta.get("client_id") or "")
        if cid:
            if not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", cid):
                raise FlightError("client_id must be 8-64 letters, digits, '-' or '_'.")
            with self._lock:
                for m in self.list():
                    if m.get("client_id") == cid:      # a retried upload of the same recording
                        return {**self.get(m["id"]), "duplicate": True}
        summary = self.summarize(log["cols"], meta)
        fid = uuid.uuid4().hex[:12]
        d = self.flight_dir(fid)
        d.mkdir(parents=True)
        keep = {k: meta[k] for k in ("source", "pilot", "flight_mode", "camera", "env", "policy_id", "events",
                                      "video_fps", "client", "notes", "axis_check", "liftoff", "client_id") if k in meta}
        out = {"id": fid, "name": str(meta.get("name") or "Flight")[:80], "created": time.time(),
               "track": meta["track"], "summary": summary, "has_video": bool(video or video_path), **keep}
        if video:
            ext = video_ext if video_ext in VIDEO_EXT else ".webm"
            (d / f"video{ext}").write_bytes(video)
            out["video_file"] = f"video{ext}"
            out["video_bytes"] = len(video)
        elif video_path is not None and Path(video_path).is_file():
            ext = Path(video_path).suffix.lower() if Path(video_path).suffix.lower() in VIDEO_EXT else ".mp4"
            shutil.move(str(video_path), d / f"video{ext}")
            out["video_file"] = f"video{ext}"
            out["video_bytes"] = (d / f"video{ext}").stat().st_size
        else:
            out["has_video"] = False
        if raw:
            (d / "raw.json").write_text(json.dumps(raw, separators=(",", ":")), encoding="utf-8")
            out["has_raw"] = True
        (d / "log.json").write_text(json.dumps(log, separators=(",", ":")), encoding="utf-8")
        (d / "meta.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        return out

    # ------------------------------------------------------------------- read
    def get(self, fid: str) -> dict:
        p = self.flight_dir(fid) / "meta.json"
        if not p.is_file():
            raise KeyError(fid)
        return json.loads(p.read_text(encoding="utf-8"))

    def list(self) -> list[dict]:
        out = []
        for p in self.dir.glob("*/meta.json"):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
                m.pop("track", None)
                out.append(m)
            except Exception:
                continue
        return sorted(out, key=lambda m: m["created"], reverse=True)

    def delete(self, fid: str) -> None:
        d = self.flight_dir(fid)
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    def csv_bytes(self, fid: str) -> bytes:
        log = json.loads((self.flight_dir(fid) / "log.json").read_text(encoding="utf-8"))["cols"]
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(COLS)
        for row in zip(*[log[c] for c in COLS]):
            w.writerow(row)
        return buf.getvalue().encode("utf-8")


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._ -]+", "_", s)[:80]
