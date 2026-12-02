"""Render the tracking HUD (same layout as the browser overlay) into an MP4."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import tools
from .runner import CancelToken, StepFailed

COL = {0: (120, 255, 120), 1: (60, 200, 255), 2: (60, 140, 255), 3: (80, 80, 255)}  # BGR
NAMES = ["LOCKED", "DEGRADED", "COAST", "LOST"]


def _fmt(v, unit, nd=0, plus=False):
    if v is None:
        return "  --"
    return f"{v:+.{nd}f}{unit}" if plus else f"{v:.{nd}f}{unit}"


def draw_hud(img: np.ndarray, c: dict, pred: list, i: int, taus: list[float], show_range: bool) -> None:
    H, W = img.shape[:2]
    sc = max(0.5, min(W, H) / 720.0)
    th = max(1, int(round(2 * sc)))
    st = c["state"][i]
    col = COL[st]
    cx, cy = c["x"][i] * W, c["y"][i] * H
    bw, bh = max(10, c["w"][i] * W), max(10, c["h"][i] * H)
    # trail
    j0 = max(0, i - 60)
    pts = np.array([[c["x"][j] * W, c["y"][j] * H] for j in range(j0, i + 1)], np.int32)
    if len(pts) > 1:
        cv2.polylines(img, [pts], False, (255, 170, 60), max(1, th - 1), cv2.LINE_AA)
    # prediction path
    path = [(int(cx), int(cy))] + [(int(p["x"][i] * W), int(p["y"][i] * H)) for p in pred]
    for a, b in zip(path[:-1], path[1:]):
        cv2.line(img, a, b, (170, 120, 255), max(1, th - 1), cv2.LINE_AA)
    for p, tau in zip(pred, taus):
        q = (int(p["x"][i] * W), int(p["y"][i] * H))
        cv2.circle(img, q, int(5 * sc), (170, 120, 255), -1, cv2.LINE_AA)
        cv2.putText(img, f"+{int(tau)}s", (q[0] + int(8 * sc), q[1] - int(6 * sc)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * sc, (200, 170, 255), max(1, th - 1), cv2.LINE_AA)
    # corner brackets
    x0, y0, x1, y1 = int(cx - bw / 2 - 4 * sc), int(cy - bh / 2 - 4 * sc), int(cx + bw / 2 + 4 * sc), int(cy + bh / 2 + 4 * sc)
    L = max(6, int(min(x1 - x0, y1 - y0) * 0.3))
    for (px, py, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(img, (px, py), (px + dx * L, py), col, th, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * L), col, th, cv2.LINE_AA)
    # telemetry panel
    lines = [("TARGET", None)]
    if show_range:
        lines += [("RNG", _fmt(c["rng"][i], " m", 0)), ("SPD", _fmt(c["spd"][i], " m/s", 1)),
                  ("V/S", _fmt(c["vs"][i], " m/s", 1, True)), ("CLS", _fmt(c["cls"][i], " m/s", 1, True))]
    ttc = c["ttc"][i]
    lines.append(("TTC", "--" if ttc is None or ttc > 99 else f"{ttc:.1f} s"))
    fs = 0.55 * sc
    px0 = min(W - int(190 * sc), max(4, x1 + int(10 * sc)))
    py0 = max(int(20 * sc), min(H - int(len(lines) * 20 * sc) - 4, y0))
    ov = img.copy()
    cv2.rectangle(ov, (px0 - 6, py0 - int(16 * sc)), (px0 + int(180 * sc), py0 + int((len(lines) - 1) * 20 * sc) + 8), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.45, img, 0.55, 0, img)
    for k, (a, b) in enumerate(lines):
        y = py0 + int(k * 20 * sc)
        cv2.putText(img, a, (px0, y), cv2.FONT_HERSHEY_SIMPLEX, fs, col, max(1, th - 1), cv2.LINE_AA)
        if b:
            cv2.putText(img, b, (px0 + int(60 * sc), y), cv2.FONT_HERSHEY_SIMPLEX, fs, (235, 235, 235), max(1, th - 1), cv2.LINE_AA)
    # lock bar
    bx, by, bwid = int(16 * sc), H - int(28 * sc), int(220 * sc)
    cv2.rectangle(img, (bx, by), (bx + bwid, by + int(10 * sc)), (60, 60, 60), -1)
    cv2.rectangle(img, (bx, by), (bx + int(bwid * c["conf"][i]), by + int(10 * sc)), col, -1)
    cv2.putText(img, f"{NAMES[st]}  CONF {int(c['conf'][i] * 100)}%", (bx, by - int(6 * sc)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55 * sc, col, max(1, th - 1), cv2.LINE_AA)


def render(video: str | Path, track_json: Path, out_mp4: Path, *, log: Callable[[str], None],
           token: CancelToken, progress: Callable[[float, str], None], max_side: int = 1280) -> Path:
    tr = json.loads(Path(track_json).read_text(encoding="utf-8"))
    c, pred, meta = tr["cols"], tr["pred"], tr["meta"]
    n = len(c["t"])
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise StepFailed("Cannot reopen video for rendering.")
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = min(1.0, max_side / max(W0, H0))
    W, H = int(W0 * s) // 2 * 2, int(H0 * s) // 2 * 2
    fps = float(meta["fps"]) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, c["t"][0] * 1000.0)
    ffmpeg = tools.find("ffmpeg")
    proc = None
    writer = None
    if ffmpeg:
        proc = subprocess.Popen(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{W}x{H}", "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    else:
        log("FFmpeg not found: writing mp4v (may not play in browsers).")
        writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    show_range = meta["size_m"] > 0
    try:
        for i in range(n):
            ok, fr = cap.read()
            if not ok:
                break
            if i % 25 == 0:
                token.check()
                progress(i / n, "Rendering annotated video")
            if (W, H) != (W0, H0):
                fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            draw_hud(fr, c, pred, i, meta["taus"], show_range)
            if proc:
                proc.stdin.write(fr.tobytes())
            else:
                writer.write(fr)
    finally:
        cap.release()
        if proc:
            try:
                proc.stdin.close()
            except Exception:
                pass
            proc.wait()
            if proc.stderr:
                proc.stderr.close()
        if writer:
            writer.release()
    return out_mp4
