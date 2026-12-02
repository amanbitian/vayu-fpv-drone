"""Liftoff (LuGus Studios FPV simulator) data integration.

Two sources, both converted into the app's flight format (spatial3d.flights) so recorded Liftoff
sessions sit next to the built-in simulator's flights and get the same feature analysis:

1. **Replays** that Liftoff already saves (``Recordings/**/*.xml``). Each holds a base64 blob
   ``statesByte`` with layout ``POSITION_STICKS``: 48-byte little-endian records at ~10 Hz =
   position (3 x f32, Unity metres), rotation quaternion (x, y, z, w), sticks (throttle 0..1, yaw,
   pitch, roll -1..1) and game time (s). The layout was decoded from the user's own files; the
   stick order was identified by correlating each stick with the body rotation rate about each axis
   (see tests/test_liftoff.py and ARCHITECTURE.md section 11).
2. **Live UDP telemetry**. Liftoff streams packets to the endpoint named in
   ``TelemetryConfiguration.json`` in its data folder. Fields are written in the order listed in
   ``StreamFormat``; sizes per field are below. Endianness and the attitude component order are not
   officially documented, so the recorder checks them against the data (quaternion norm, upright at
   rest) and reports what it detected.

Frames: Unity is left-handed, y-up (body: x right, y up, z forward). The app uses a right-handed,
z-up world (x, y = Unity x, z; z = up) and body axes x forward, y left, z up.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from . import tools

# ----------------------------------------------------------------------------- paths
def data_dir() -> Path:
    """Liftoff's Unity persistent-data folder (where Recordings/, Player.log and the telemetry config live)."""
    if os.name == "nt":
        return Path(os.environ.get("USERPROFILE", "~")).expanduser() / "AppData" / "LocalLow" / "LuGus Studios" / "Liftoff"
    return Path("~/.config/unity3d/LuGus Studios/Liftoff").expanduser()


CONFIG_NAME = "TelemetryConfiguration.json"
STREAM_FIELDS = {              # name -> number of float32 values (MotorRPM: uint8 count + count floats)
    "Timestamp": 1, "Position": 3, "Attitude": 4, "Velocity": 3, "Gyro": 3, "Input": 4, "Battery": 2,
    "MotorRPM": None,
}
DEFAULT_FORMAT = ["Timestamp", "Position", "Attitude", "Velocity", "Gyro", "Input", "Battery", "MotorRPM"]


# ------------------------------------------------------------------- frame conversion
A_WORLD = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], float)     # unity world -> app world (y<->z)
B_BODY = np.array([[0, 0, 1], [-1, 0, 0], [0, 1, 0]], float)     # unity body (R,U,F) -> app body (F,L,U)


def _rot_xyzw(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - w * z); R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y); R[:, 2, 1] = 2 * (y * z + w * x); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Robust (Shepperd) rotation-matrix -> quaternion, vectorised. Returns w, x, y, z with w >= 0."""
    m = R
    d0, d1, d2 = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    tr = d0 + d1 + d2
    # Shepperd: pick, per sample, the numerically safest of the four formulas (all evaluated vectorised)
    case = np.where(tr > 0, 0, np.where((d0 > d1) & (d0 > d2), 1, np.where(d1 > d2, 2, 3)))
    s0 = 2.0 * np.sqrt(np.maximum(tr + 1.0, 1e-12))
    s1 = 2.0 * np.sqrt(np.maximum(1.0 + d0 - d1 - d2, 1e-12))
    s2 = 2.0 * np.sqrt(np.maximum(1.0 + d1 - d0 - d2, 1e-12))
    s3 = 2.0 * np.sqrt(np.maximum(1.0 + d2 - d0 - d1, 1e-12))
    a21, a12, a02, a20, a10, a01 = m[:, 2, 1], m[:, 1, 2], m[:, 0, 2], m[:, 2, 0], m[:, 1, 0], m[:, 0, 1]
    cand = np.stack([
        np.stack([0.25 * s0, (a21 - a12) / s0, (a02 - a20) / s0, (a10 - a01) / s0], 1),
        np.stack([(a21 - a12) / s1, 0.25 * s1, (a01 + a10) / s1, (a02 + a20) / s1], 1),
        np.stack([(a02 - a20) / s2, (a01 + a10) / s2, 0.25 * s2, (a12 + a21) / s2], 1),
        np.stack([(a10 - a01) / s3, (a02 + a20) / s3, (a12 + a21) / s3, 0.25 * s3], 1),
    ], 0)
    q = cand[case, np.arange(len(m))]
    q *= np.where(q[:, :1] < 0, -1.0, 1.0)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def unity_to_app(pos_u: np.ndarray, quat_xyzw: np.ndarray):
    """Positions and attitudes from Unity's frame to the app's frame. Returns p[N,3], R[N,3,3], q_wxyz[N,4]."""
    p = pos_u @ A_WORLD.T
    R = A_WORLD @ _rot_xyzw(quat_xyzw) @ B_BODY.T
    return p, R, _mat_to_quat_wxyz(R)


def body_rates(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Body angular velocity (rad/s) from consecutive attitudes (forward difference, last row repeated)."""
    w = np.zeros((len(R), 3))
    if len(R) < 2:
        return w
    D = np.einsum("nji,njk->nik", R[:-1], R[1:])
    dt = np.maximum(np.diff(t), 1e-4)
    # log map of the small relative rotation, via its axis-angle
    ang = np.arccos(np.clip((np.trace(D, axis1=1, axis2=2) - 1) / 2, -1, 1))
    k = np.where(ang < 1e-6, 0.5, ang / (2 * np.sin(np.maximum(ang, 1e-6))))
    v = np.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]], 1) * k[:, None]
    w[:-1] = v / dt[:, None]
    w[-1] = w[-2]
    return w


# Stick mapping into the app's convention (roll+ = roll right, pitch+ = nose down, yaw+ = turn right,
# throttle -1..1). Signs were fixed against the user's recordings (corr(stick, body rate) > 0 after
# conversion: roll ~ +wx, pitch ~ +wy, yaw ~ -wz) and are re-checked on every import (meta.axis_check).
STICK_SIGNS = {"roll": -1.0, "pitch": 1.0, "yaw": 1.0}


def sticks_to_app(thr01, yaw, pitch, roll) -> np.ndarray:
    return np.stack([STICK_SIGNS["roll"] * np.asarray(roll), STICK_SIGNS["pitch"] * np.asarray(pitch),
                     STICK_SIGNS["yaw"] * np.asarray(yaw), 2.0 * np.asarray(thr01) - 1.0], 1)


def axis_check(sticks: np.ndarray, w: np.ndarray) -> dict:
    """Correlation of each converted stick with the body rate it should command (healthy: clearly > 0)."""
    def c(a, b):
        if np.std(a) < 1e-6 or np.std(b) < 1e-6:
            return None
        return round(float(np.corrcoef(a, b)[0, 1]), 3)
    return {"roll_vs_wx": c(sticks[:, 0], w[:, 0]), "pitch_vs_wy": c(sticks[:, 1], w[:, 1]),
            "yaw_vs_minus_wz": c(sticks[:, 2], -w[:, 2])}


# ----------------------------------------------------------------- common converter
def to_flight(t, pos_u, quat_xyzw, sticks_app, *, vel_u=None, name: str, source: str, env: dict,
              extra_meta: dict | None = None, jump_mps: float = 80.0):
    """Build (meta, log) in the flights format. Velocity is taken from telemetry when present,
    otherwise differentiated from position. Respawns (position jumps) are marked as events."""
    t = np.asarray(t, float)
    t = t - t[0]
    p, R, q = unity_to_app(np.asarray(pos_u, float), np.asarray(quat_xyzw, float))
    n = len(t)
    dt = np.maximum(np.diff(t), 1e-4)
    step_v = np.vstack([np.diff(p, axis=0) / dt[:, None], np.zeros((1, 3))])
    jumps = np.where(np.linalg.norm(step_v, axis=1) > jump_mps)[0]
    if vel_u is not None:
        v = np.asarray(vel_u, float) @ A_WORLD.T
    else:
        v = np.zeros((n, 3))
        v[1:-1] = (p[2:] - p[:-2]) / np.maximum(t[2:] - t[:-2], 1e-4)[:, None]
        if n > 1:
            v[0], v[-1] = v[1], v[-2]
        for j in jumps:                         # don't differentiate across a respawn
            v[max(0, j - 1):j + 2] = 0.0
    w = body_rates(R, t)
    for j in jumps:
        w[max(0, j - 1):j + 2] = 0.0
    s = np.asarray(sticks_app, float)
    events = [{"t": round(float(t[j + 1]), 2), "type": "reset"} for j in jumps]
    speed = np.linalg.norm(v, axis=1)
    moving = np.where((speed > 1.0) & (s[:, 3] > -0.8))[0]
    if len(moving):
        events.insert(0, {"t": round(float(t[moving[0]]), 2), "type": "liftoff"})
    ground = float(np.percentile(p[:, 2], 1))
    cols = {
        "t": t, "sr": s[:, 0], "sp": s[:, 1], "sy": s[:, 2], "st": s[:, 3],
        "ar": s[:, 0], "ap": s[:, 1], "ay": s[:, 2], "at": s[:, 3],
        "px": p[:, 0], "py": p[:, 1], "pz": p[:, 2] - ground, "vx": v[:, 0], "vy": v[:, 1], "vz": v[:, 2],
        "qw": q[:, 0], "qx": q[:, 1], "qy": q[:, 2], "qz": q[:, 3], "wx": w[:, 0], "wy": w[:, 1], "wz": w[:, 2],
        "thr": (s[:, 3] + 1) / 2, "gate": np.zeros(n), "windx": np.zeros(n), "windy": np.zeros(n),
        "windz": np.zeros(n), "armed": np.ones(n),
    }
    start = [round(float(cols["px"][0]), 3), round(float(cols["py"][0]), 3), round(float(cols["pz"][0]), 3)]
    meta = {
        "name": name, "source": source, "pilot": "Liftoff", "flight_mode": env.get("flight_mode", "acro"),
        "track": {"gates": [], "obstacles": [], "radius": 1.0, "start": {"pos": start, "yaw": 0.0},
                  "environment": env.get("environment")},
        "env": {**env, "altitude_reference": "z = 0 at the 1st-percentile height of this flight (terrain is unknown)"},
        "events": events, "summary": {"crashed": bool(env.get("crashed", False)), "complete": False, "gates": 0},
        "axis_check": axis_check(s[:-1], w[:-1]) if n > 3 else None,
        **(extra_meta or {}),
    }
    return meta, {"dt": float(np.median(dt)) if n > 1 else 0.1, "cols": {k: np.asarray(c, float).tolist() for k, c in cols.items()}}


# --------------------------------------------------------------------------- replays
RECORD = 48


def _tag(text: str, name: str):
    m = re.search(rf"<{name}>(.*?)</{name}>", text, re.S)
    return m.group(1).strip() if m else None


def replay_info(path: Path) -> dict:
    head = path.read_text(encoding="utf-8", errors="replace")
    info = {"file": path.name, "folder": path.parent.name, "bytes": path.stat().st_size,
            "name": _tag(head, "name") or path.stem, "environment": _tag(head, "environment"),
            "gamemode": _tag(head, "gamemode"), "game_version": _tag(head, "gameVersion"),
            "crashed": (_tag(head, "isCrashed") or "").lower() == "true", "layout": _tag(head, "stateLayout"),
            "total_time_s": float(_tag(head, "totalTime") or 0), "created": _tag(head, "creationTime"),
            "drone": None, "lap_times": [], "flight_mode": None}
    m = re.search(r"<droneConfiguration>.*?<name>(.*?)</name>", head, re.S)
    info["drone"] = m.group(1) if m else None
    m = re.search(r"<flightMode>\s*<selected>(.*?)</selected>", head, re.S)
    info["flight_mode"] = m.group(1) if m else None
    lt = _tag(head, "lapTimes")
    if lt:
        info["lap_times"] = [float(x) for x in re.findall(r"<float>([-0-9.eE]+)</float>", lt)]
    return info


def parse_replay(path: Path) -> tuple[dict, np.ndarray]:
    text = path.read_text(encoding="utf-8", errors="replace")
    info = replay_info(path)
    if info["layout"] != "POSITION_STICKS":
        raise ValueError(f"Unsupported replay layout '{info['layout']}' (only POSITION_STICKS is decoded).")
    blob = _tag(text, "statesByte")
    if not blob:
        raise ValueError("Replay contains no recorded states.")
    raw = base64.b64decode(blob)
    n = len(raw) // RECORD
    if n < 3:
        raise ValueError("Replay is too short.")
    rec = np.frombuffer(raw[: n * RECORD], dtype="<f4").reshape(n, 12).astype(float)
    if not np.all(np.isfinite(rec)):
        rec = rec[np.all(np.isfinite(rec), axis=1)]
    qn = np.linalg.norm(rec[:, 3:7], axis=1)
    if np.median(np.abs(qn - 1)) > 1e-3:
        raise ValueError("Replay rotation data is not a unit quaternion - unknown format version.")
    return info, rec


def replay_to_flight(path: Path) -> tuple[dict, dict]:
    info, rec = parse_replay(path)
    sticks = sticks_to_app(rec[:, 7], rec[:, 8], rec[:, 9], rec[:, 10])
    env = {"environment": info["environment"], "gamemode": info["gamemode"], "crashed": info["crashed"],
           "flight_mode": (info["flight_mode"] or "acro").lower(), "game_version": info["game_version"],
           "drone": info["drone"], "sample_rate_hz": round(1 / max(np.median(np.diff(rec[:, 11])), 1e-3), 2)}
    name = f"Liftoff · {info['name']} · {info['environment']}"
    return to_flight(rec[:, 11], rec[:, 0:3], rec[:, 3:7], sticks, name=name[:80], source="liftoff-replay",
                     env=env, extra_meta={"liftoff": {"replay_file": f"{info['folder']}/{info['file']}",
                                                       "created": info["created"], "lap_times": info["lap_times"],
                                                       "total_time_s": info["total_time_s"]}})


def list_replays(root: Path | None = None) -> list[dict]:
    base = (root or data_dir()) / "Recordings"
    out = []
    if base.is_dir():
        for p in sorted(base.rglob("*.xml")):
            try:
                out.append(replay_info(p))
            except Exception as e:  # noqa: BLE001
                out.append({"file": p.name, "folder": p.parent.name, "error": str(e)})
    return out


def resolve_replay(rel: str, root: Path | None = None) -> Path:
    base = ((root or data_dir()) / "Recordings").resolve()
    p = (base / rel).resolve()
    if base not in p.parents or p.suffix.lower() != ".xml" or not p.is_file():
        raise FileNotFoundError(rel)
    return p


# ------------------------------------------------------------------ telemetry config
def make_config(port: int, fields: list[str] | None = None) -> dict:
    return {"EndPoint": f"127.0.0.1:{int(port)}", "StreamFormat": list(fields or DEFAULT_FORMAT)}


def _load_state(state_file: Path | None) -> dict:
    try:
        return json.loads(Path(state_file).read_text(encoding="utf-8")) if state_file and Path(state_file).exists() else {}
    except Exception:  # noqa: BLE001
        return {}


def _save_state(state_file: Path | None, state: dict) -> None:
    if not state_file:
        return
    Path(state_file).parent.mkdir(parents=True, exist_ok=True)
    if state:
        Path(state_file).write_text(json.dumps(state, indent=1), encoding="utf-8")
    elif Path(state_file).exists():
        Path(state_file).unlink()


def config_state(root: Path | None = None, state_file: Path | None = None) -> dict:
    """Is the current config the one this app installed (unchanged), and is there a previous one to restore?"""
    path = (root or data_dir()) / CONFIG_NAME
    st = _load_state(state_file)
    current = path.read_text(encoding="utf-8") if path.exists() else None
    managed = bool(st) and current is not None and current == st.get("installed")
    return {"present": current is not None, "managed_by_app": managed,
            "changed_since_install": bool(st) and current is not None and not managed,
            "previous_backup": st.get("backup") if st.get("backup") and Path(st["backup"]).exists() else None}


def install_config(port: int, root: Path | None = None, state_file: Path | None = None) -> dict:
    """Write TelemetryConfiguration.json. A config the user had before is backed up once and remembered,
    so 'remove' can put it back. Re-installing over our own file never overwrites that original backup."""
    d = root or data_dir()
    if not d.is_dir():
        raise FileNotFoundError(f"Liftoff data folder not found: {d}")
    path = d / CONFIG_NAME
    st = _load_state(state_file)
    ours = st and path.exists() and path.read_text(encoding="utf-8") == st.get("installed")
    backup = st.get("backup") if ours else None
    if path.exists() and not ours:                         # someone else's config: keep it safe
        backup = str(d / f"{CONFIG_NAME}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copy2(path, backup)
    text = json.dumps(make_config(port), indent=2)
    path.write_text(text, encoding="utf-8")
    _save_state(state_file, {"installed": text, "backup": backup, "path": str(path), "at": time.time()})
    return {"path": str(path), "backup": backup}


def remove_config(root: Path | None = None, state_file: Path | None = None, force: bool = False) -> dict:
    """Remove the app's config and restore the user's previous one, if any. A config that was edited
    outside the app after installation (or that the app never installed) is left alone unless force=True."""
    d = root or data_dir()
    path = d / CONFIG_NAME
    st = _load_state(state_file)
    cs = config_state(d, state_file)
    if not cs["present"]:
        _save_state(state_file, {})
        return {"removed": False, "restored": None, "reason": "No telemetry config is installed."}
    if not cs["managed_by_app"] and not force:
        why = ("it was changed outside the app after installation" if cs["changed_since_install"]
               else "this app did not install it")
        return {"removed": False, "restored": None, "reason": f"Left in place because {why}. Use force to remove it."}
    path.unlink()
    restored = None
    if st.get("backup") and Path(st["backup"]).exists():
        shutil.move(st["backup"], path)
        restored = str(path)
    _save_state(state_file, {})
    return {"removed": True, "restored": restored, "reason": None}


def read_config(root: Path | None = None) -> dict | None:
    path = (root or data_dir()) / CONFIG_NAME
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except Exception:  # noqa: BLE001
        return {"error": "unreadable"}


# ----------------------------------------------------------------- packet parsing
def parse_packet(data: bytes, fields: list[str], endian: str = "<") -> dict:
    """Decode one packet; raises ValueError for any packet that doesn't fit the StreamFormat."""
    out, off = {}, 0
    try:
        for name in fields:
            n = STREAM_FIELDS.get(name)
            if name == "MotorRPM":
                cnt = data[off]; off += 1
                out[name] = list(struct.unpack_from(f"{endian}{cnt}f", data, off)); off += 4 * cnt
            elif n is None:
                raise ValueError(f"Unknown telemetry field {name}")
            else:
                out[name] = list(struct.unpack_from(f"{endian}{n}f", data, off)); off += 4 * n
    except (struct.error, IndexError) as e:
        raise ValueError(f"Packet of {len(data)} bytes is shorter than the configured StreamFormat") from e
    if off != len(data):
        raise ValueError(f"Packet length {len(data)} does not match the configured StreamFormat ({off} bytes)")
    return out


def detect_attitude_order(att: np.ndarray, speed: np.ndarray | None = None) -> tuple[str, float]:
    """Telemetry attitude component order is undocumented ("w,x,y,z" per one community post; replays use
    x,y,z,w). Choose the order under which the drone is most upright when slow (a quad mostly hovers
    level and starts level on the ground)."""
    sel = np.ones(len(att), bool) if speed is None else speed < max(2.0, np.percentile(speed, 20))
    best, score = "xyzw", -2.0
    for order in ("xyzw", "wxyz"):
        q = att[sel] if order == "xyzw" else att[sel][:, [1, 2, 3, 0]]
        up = _rot_xyzw(q)[:, 1, 1]               # body-up (unity y) dotted with world-up
        s = float(np.mean(up))
        if s > score:
            best, score = order, s
    return best, round(score, 3)


def decode_packets(payloads: list[bytes], fields: list[str]) -> tuple[dict, np.ndarray | None, np.ndarray]:
    """Decode many packets at once. All packets of one session have the same layout (same StreamFormat,
    same motor count), so they are stacked into one byte matrix and sliced by offset - far cheaper in
    time and memory than one Python dict per packet."""
    if not payloads:
        return {}, None, np.zeros(0, bool)
    sizes = np.array([len(p) for p in payloads])
    size = int(np.bincount(sizes).argmax())               # dominant packet size
    keep = [p for p in payloads if len(p) == size]
    mat = np.frombuffer(b"".join(keep), dtype=np.uint8).reshape(-1, size)
    out, off, rpm = {}, 0, None
    for name in fields:
        if name == "MotorRPM":
            cnt = int(mat[0, off])
            off += 1
            rpm = mat[:, off:off + 4 * cnt].copy().view("<f4").astype(float)
            off += 4 * cnt
            continue
        n = STREAM_FIELDS[name]
        out[name] = mat[:, off:off + 4 * n].copy().view("<f4").astype(float)
        off += 4 * n
    return out, rpm, sizes == size


# ------------------------------------------------------------------ live recorder
class TelemetryRecorder:
    """UDP listener for Liftoff telemetry (+ optional FFmpeg capture of the Liftoff window)."""

    SPOOL_HDR = struct.Struct("<dH")            # receive time (s), payload length

    def __init__(self, port: int = 9001, fields: list[str] | None = None, spool_dir: Path | None = None,
                 min_free_bytes: int = 1 << 30) -> None:
        """Packets are spooled to a file on disk as they arrive (never accumulated in memory), so a long
        session can't exhaust RAM. Recording stops by itself if free disk space drops below min_free_bytes."""
        import collections
        import tempfile
        self.port, self.fields = int(port), list(fields or DEFAULT_FORMAT)
        self.spool_dir = Path(spool_dir or tempfile.gettempdir())
        self.spool_path: Path | None = None
        self._spool = None
        self.min_free = int(min_free_bytes)
        self.packets = 0
        self._recent = collections.deque(maxlen=2000)
        self._last = None
        self.stop_reason = None
        self.errors = 0
        self.last_error = ""
        self.running = False
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self.started = 0.0
        self.video_proc: subprocess.Popen | None = None
        self.video_path: Path | None = None
        self.video_started = None
        self.video_error = ""
        self.video_encoder = None

    # -------------------------------------------------------------- lifecycle
    def start(self, video_path: Path | None = None, window_title: str = "Liftoff") -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", self.port))            # loopback only
        s.settimeout(0.25)
        self.spool_dir.mkdir(parents=True, exist_ok=True)
        self.spool_path = self.spool_dir / f"_telemetry_{self.port}_{int(time.time() * 1000)}.bin"
        self._spool = open(self.spool_path, "wb", buffering=1 << 20)
        self._sock, self.running, self.started = s, True, time.time()
        self._thread = threading.Thread(target=self._loop, name="liftoff-udp", daemon=True)
        self._thread.start()
        if video_path is not None:
            self._start_video(video_path, window_title)

    def _start_video(self, path: Path, title: str) -> None:
        ff = tools.find("ffmpeg")
        if not ff or os.name != "nt":
            self.video_error = "Window capture needs FFmpeg on Windows (gdigrab); telemetry is still recorded."
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        from . import gpu
        grab = ["-f", "gdigrab", "-framerate", "30", "-draw_mouse", "0", "-i", f"title={title}"]
        cpu_cmd = [ff, "-hide_banner", "-loglevel", "error", *grab, "-c:v", "libx264", "-preset", "ultrafast",
                   "-crf", "23", "-pix_fmt", "yuv420p", "-y", str(path)]
        attempts = []
        amf = gpu.ffmpeg_amf_encode_args()
        if amf:   # encode on the chosen GPU (R9700) so the CPU and the gaming GPU are left alone
            pre, chain, enc = amf
            attempts.append(("gpu", [ff, "-hide_banner", "-loglevel", "error", *pre, *grab,
                                     "-vf", ",".join(chain), *enc, "-y", str(path)]))
        attempts.append(("cpu", cpu_cmd))
        errors = []
        for kind, cmd in attempts:
            try:
                self.video_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                                   stderr=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)
            except OSError as e:
                errors.append(f"{kind}: {e}")
                continue
            self.video_path, self.video_started = path, time.time()
            time.sleep(0.8)
            if self.video_proc.poll() is None:
                self.video_encoder = "h264_amf on " + str(gpu.preferred()) if kind == "gpu" else "libx264 (CPU)"
                self.video_error = ""
                return
            err = (self.video_proc.stderr.read() or b"").decode("utf-8", "replace").strip()
            errors.append(f"{kind}: {err[:160] or 'ffmpeg exited'}")
            self.video_proc, self.video_path = None, None
        self.video_error = f"Could not capture a window titled '{title}' ({'; '.join(errors)})."

    def _loop(self) -> None:
        while self.running:
            try:
                data, _ = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            now = time.time()
            try:
                parse_packet(data, self.fields)            # validate; the bytes themselves are spooled
            except Exception as e:  # noqa: BLE001
                self.errors += 1
                self.last_error = str(e)
                continue
            self._spool.write(self.SPOOL_HDR.pack(now, len(data)) + data)
            self.packets += 1
            self._recent.append(now)
            self._last = now
            if self.packets % 2000 == 0 and shutil.disk_usage(self.spool_dir).free < self.min_free:
                self.stop_reason = (f"Recording stopped automatically: less than {self.min_free / 2**30:.1f} GiB "
                                    "of free disk space left.")
                self.running = False

    def stop(self) -> None:
        self.running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._sock:
            self._sock.close()
        if self._spool is not None:
            self._spool.close()
            self._spool = None
        if self.video_proc is not None:
            try:
                self.video_proc.communicate(b"q", timeout=10)    # lets FFmpeg finalise the MP4
            except Exception:  # noqa: BLE001
                self.video_proc.kill()
            self.video_proc = None

    def cleanup(self) -> None:
        """Delete the spool file (after the flight was saved, or if it wasn't worth saving)."""
        if self.spool_path and self.spool_path.exists():
            try:
                self.spool_path.unlink()
            except OSError:
                pass

    def read_spool(self) -> tuple[np.ndarray, list[bytes]]:
        recv, payloads = [], []
        if not self.spool_path or not self.spool_path.exists():
            return np.zeros(0), []
        hs = self.SPOOL_HDR.size
        with open(self.spool_path, "rb") as fh:
            buf = fh.read()
        off = 0
        while off + hs <= len(buf):
            t, n = self.SPOOL_HDR.unpack_from(buf, off)
            off += hs
            payloads.append(buf[off:off + n])
            recv.append(t)
            off += n
        return np.array(recv), payloads

    def status(self) -> dict:
        n = self.packets
        now = time.time()
        recent = [r for r in list(self._recent)[-1000:] if now - r < 2.0]
        return {"running": self.running, "port": self.port, "packets": n, "errors": self.errors,
                "last_error": self.last_error, "rate_hz": round(len(recent) / 2.0, 1),
                "seconds": round(now - self.started, 1) if self.started else 0,
                "last_packet_age_s": round(now - self._last, 2) if self._last else None,
                "spool_bytes": self.spool_path.stat().st_size if self.spool_path and self.spool_path.exists() else 0,
                "stop_reason": self.stop_reason, "finished": bool(getattr(self, "finished", False)),
                "video": bool(self.video_path), "video_error": self.video_error,
                "video_encoder": self.video_encoder}

    # ------------------------------------------------------------ conversion
    def to_flight(self, name: str) -> tuple[dict, dict]:
        if self.packets < 10:
            raise ValueError("Fewer than 10 telemetry packets were received - is Liftoff running and flying, "
                             "and is the telemetry config installed?")
        recv, payloads = self.read_spool()
        d, rpm, same = decode_packets(payloads, self.fields)
        recv = recv[same]                            # (a session whose motor count changed keeps the main layout)
        if "Position" not in d or "Attitude" not in d:
            raise ValueError("StreamFormat must include Position and Attitude.")
        t = d["Timestamp"][:, 0] if "Timestamp" in d else recv - recv[0]
        if np.any(np.diff(t) <= 0):                 # game clock reset / paused: fall back to receive time
            t = recv - recv[0]
        speed = np.linalg.norm(d["Velocity"], axis=1) if "Velocity" in d else None
        order, upright = detect_attitude_order(d["Attitude"], speed)
        q = d["Attitude"] if order == "xyzw" else d["Attitude"][:, [1, 2, 3, 0]]
        if "Input" in d:
            thr, yaw, pitch, roll = d["Input"].T
            sticks = sticks_to_app(thr, yaw, pitch, roll)
        else:
            sticks = np.tile([0, 0, 0, -1.0], (len(t), 1))
        extra = {"liftoff": {"telemetry_fields": self.fields, "attitude_order": order,
                             "upright_score": upright, "packets": int(len(recv)), "parse_errors": self.errors,
                             "receive_rate_hz": round((len(recv) - 1) / max(recv[-1] - recv[0], 1e-3), 1),
                             "video_offset_s": round(self.video_started - recv[0], 3) if self.video_started else None,
                             "video_error": self.video_error or None, "video_encoder": self.video_encoder}}
        meta, log = to_flight(t, d["Position"], q, sticks, vel_u=d.get("Velocity"), name=name,
                              source="liftoff-telemetry", env={"environment": None, "flight_mode": "acro"},
                              extra_meta=extra)
        raw = {"recv_time": (recv - recv[0]).round(4).tolist(), **{k: v.round(5).tolist() for k, v in d.items()}}
        if rpm is not None:
            raw["MotorRPM"] = rpm.round(2).tolist()
        return meta, log, raw
