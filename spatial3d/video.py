"""Video probing, frame extraction and frame filtering (FFmpeg preferred, OpenCV fallback)."""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import tools
from .config import BLUR_THRESHOLD_DEFAULT, DUPLICATE_THRESHOLD_DEFAULT
from .runner import CancelToken, run

THUMB = (320, 180)


# ---------------------------------------------------------------- probing
def probe(path: str | Path) -> dict:
    """Return duration/resolution/fps/codec using ffprobe if available, else OpenCV."""
    path = str(path)
    ffprobe = tools.find("ffprobe")
    if ffprobe:
        try:
            r = subprocess.run(
                [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                 "stream=width,height,codec_name,r_frame_rate,nb_frames,duration:"
                 "stream_side_data=rotation:format=duration",
                 "-of", "json", path],
                capture_output=True, text=True, timeout=60)
            if r.returncode == 0:
                d = json.loads(r.stdout)
                s = d["streams"][0]
                num, den = (s.get("r_frame_rate") or "0/1").split("/")
                fps = float(num) / float(den) if float(den) else 0.0
                dur = float(s.get("duration") or d.get("format", {}).get("duration") or 0)
                w, h = int(s["width"]), int(s["height"])
                for sd in s.get("side_data_list", []) or []:
                    if abs(int(sd.get("rotation", 0))) in (90, 270):
                        w, h = h, w
                return {"duration": dur, "width": w, "height": h, "fps": fps,
                        "codec": s.get("codec_name", "unknown"), "backend": "ffprobe"}
        except Exception:
            pass
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video file (unsupported or corrupt).")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).strip() or "unknown"
        dur = n / fps if fps > 0 else 0.0
        if w <= 0 or h <= 0 or dur <= 0:
            raise ValueError("Video has no readable frames.")
        return {"duration": dur, "width": w, "height": h, "fps": fps,
                "codec": codec, "backend": "opencv"}
    finally:
        cap.release()


# ------------------------------------------------------------- planning
def plan_sampling(duration: float, preset: dict, max_frames: int | None = None,
                  fps: float | None = None) -> float:
    """Effective extraction fps: preset fps reduced to respect the frame budget."""
    target = fps or preset["fps"]
    budget = max_frames or preset["max_frames"]
    if duration <= 0:
        return target
    return max(0.05, min(target, budget / duration))


def scaled_size(w: int, h: int, max_dim: int) -> tuple[int, int]:
    m = max(w, h)
    if m <= max_dim:
        return w - w % 2, h - h % 2
    s = max_dim / m
    return max(2, int(w * s) // 2 * 2), max(2, int(h * s) // 2 * 2)


# ------------------------------------------------------------ extraction
def extract_frames(video: str | Path, out_dir: str | Path, *, fps: float, max_dim: int,
                   info: dict, log: Callable[[str], None], token: CancelToken,
                   hard_cap: int) -> list[Path]:
    """Extract frames at `fps` into out_dir as frame_%05d.jpg and return the paths."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    ffmpeg = tools.find("ffmpeg")
    ow, oh = scaled_size(info["width"], info["height"], max_dim)
    if ffmpeg:
        from . import gpu
        hw = gpu.ffmpeg_decode_args()
        # Decode on the chosen GPU first (bit-identical frames, ~3x faster on 4K HEVC), then CPU.
        for attempt in ([hw] if hw else []) + [[]]:
            try:
                for f in out_dir.glob("frame_*.jpg"):
                    f.unlink()
                if attempt:
                    log(f"Decoding on GPU {gpu.preferred()} ({' '.join(attempt)})")
                run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *attempt, "-i", str(video),
                     "-vf", f"fps={fps:.5f},scale={ow}:{oh}:flags=lanczos", "-q:v", "2",
                     "-frames:v", str(hard_cap), str(out_dir / "frame_%05d.jpg")],
                    log=log, token=token, name="ffmpeg")
                frames = sorted(out_dir.glob("frame_*.jpg"))
                if frames:
                    return frames
                log("FFmpeg produced no frames" + ("; retrying with CPU decoding." if attempt else "."))
            except Exception as e:  # StepFailed etc. -> next attempt (Cancelled re-raised below)
                token.check()
                log(f"FFmpeg failed ({e})" + ("; retrying with CPU decoding." if attempt else "."))
        log("Falling back to OpenCV.")
    return _extract_opencv(video, out_dir, fps, (ow, oh), log, token, hard_cap)


def _extract_opencv(video, out_dir: Path, fps: float, size: tuple[int, int],
                    log, token: CancelToken, hard_cap: int) -> list[Path]:
    log("Extracting frames with OpenCV.")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("Cannot open video for frame extraction.")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1.0, src_fps / fps)
    next_pick = 0.0
    idx = 0
    out: list[Path] = []
    try:
        while len(out) < hard_cap:
            if idx % 30 == 0:
                token.check()
            ok = cap.grab()
            if not ok:
                break
            if idx + 1e-9 >= next_pick:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if (frame.shape[1], frame.shape[0]) != size:
                    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                p = out_dir / f"frame_{len(out) + 1:05d}.jpg"
                cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                out.append(p)
                next_pick += step
            idx += 1
    finally:
        cap.release()
    return out


# -------------------------------------------------------------- filtering
def _reduce_flag(width: int) -> int:
    """JPEG DCT-domain downscale: decode at 1/2, 1/4 or 1/8 size while keeping >= 640 px wide."""
    if width >= 5120:
        return cv2.IMREAD_REDUCED_GRAYSCALE_8
    if width >= 2560:
        return cv2.IMREAD_REDUCED_GRAYSCALE_4
    if width >= 1280:
        return cv2.IMREAD_REDUCED_GRAYSCALE_2
    return cv2.IMREAD_GRAYSCALE


def _thumb_gray(path: Path, flag: int = cv2.IMREAD_GRAYSCALE) -> np.ndarray | None:
    img = cv2.imread(str(path), flag)
    if img is None:
        return None
    return cv2.resize(img, THUMB, interpolation=cv2.INTER_AREA)


def blur_score(gray_thumb: np.ndarray) -> float:
    return float(cv2.Laplacian(gray_thumb, cv2.CV_64F).var())


def _move_or_copy(src: Path, dst: Path) -> None:
    try:
        src.replace(dst)           # same volume: instant rename, no data copy
    except OSError:
        shutil.copy2(src, dst)


def filter_frames(frames: list[Path], keep_dir: str | Path, *,
                  blur_threshold: float = BLUR_THRESHOLD_DEFAULT,
                  dup_threshold: float = DUPLICATE_THRESHOLD_DEFAULT,
                  token: CancelToken | None = None, move: bool = True) -> dict:
    """Keep sharp, non-duplicate frames in keep_dir. Returns stats + per-frame table.

    Thumbnails are decoded in parallel at reduced JPEG resolution; kept frames are *moved*
    (not copied) out of the raw extraction folder when `move` is true.
    """
    keep_dir = Path(keep_dir)
    if keep_dir.exists():
        shutil.rmtree(keep_dir)
    keep_dir.mkdir(parents=True)
    flag = cv2.IMREAD_GRAYSCALE
    if frames:
        probe_img = cv2.imread(str(frames[0]), cv2.IMREAD_UNCHANGED)
        if probe_img is not None:
            flag = _reduce_flag(probe_img.shape[1])
    workers = max(1, min(16, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        thumbs = list(ex.map(lambda f: _thumb_gray(f, flag), frames))
    if token:
        token.check()
    rows = []
    last: np.ndarray | None = None
    kept = blurry = dups = unreadable = 0
    for f, g in zip(frames, thumbs):
        if g is None:
            unreadable += 1
            rows.append({"name": f.name, "status": "unreadable"})
            continue
        b = blur_score(g)
        if b < blur_threshold:
            blurry += 1
            rows.append({"name": f.name, "blur": round(b, 2), "status": "blurry"})
            continue
        diff = float(cv2.mean(cv2.absdiff(g, last))[0]) if last is not None else 255.0
        if diff < dup_threshold:
            dups += 1
            rows.append({"name": f.name, "blur": round(b, 2), "diff": round(diff, 2), "status": "duplicate"})
            continue
        kept += 1
        last = g
        dst = keep_dir / f"{kept:05d}.jpg"
        if move:
            _move_or_copy(f, dst)
        else:
            shutil.copy2(f, dst)
        rows.append({"name": f.name, "blur": round(b, 2), "diff": round(diff, 2), "status": "kept"})
    total = len(frames)
    blurs = [r["blur"] for r in rows if "blur" in r]
    return {
        "extracted": total, "kept": kept, "blurry": blurry, "duplicates": dups,
        "unreadable": unreadable,
        "kept_pct": round(100 * kept / total, 1) if total else 0.0,
        "duplicate_pct": round(100 * dups / total, 1) if total else 0.0,
        "blurry_pct": round(100 * blurry / total, 1) if total else 0.0,
        "blur_median": round(float(np.median(blurs)), 2) if blurs else None,
        "blur_threshold": blur_threshold, "dup_threshold": dup_threshold,
        "frames": rows,
    }


def motion_overlap_hint(frames_dir: Path, sample: int = 40) -> dict:
    """Cheap heuristic: ORB match ratio between consecutive kept frames (overlap proxy)."""
    files = sorted(frames_dir.glob("*.jpg"))
    if len(files) < 2:
        return {"pairs": 0, "median_match_ratio": None, "verdict": "too_few_frames"}
    step = max(1, len(files) // sample)
    sel = files[::step]
    orb = cv2.ORB_create(800)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ratios = []
    prev = None
    for f in sel:
        g = _thumb_gray(f)
        if g is None:
            continue
        kp, des = orb.detectAndCompute(g, None)
        if prev is not None and des is not None and prev[1] is not None and len(kp) > 20:
            m = bf.match(prev[1], des)
            good = [x for x in m if x.distance < 50]
            ratios.append(len(good) / max(1, min(len(prev[0]), len(kp))))
        prev = (kp, des)
    if not ratios:
        return {"pairs": 0, "median_match_ratio": None, "verdict": "no_features"}
    med = float(np.median(ratios))
    verdict = "good_overlap" if med > 0.25 else "weak_overlap" if med > 0.08 else "poor_overlap"
    return {"pairs": len(ratios), "median_match_ratio": round(med, 3), "verdict": verdict}


def make_samples(frames_dir: Path, samples_dir: Path, n: int = 8, width: int = 480) -> list[str]:
    files = sorted(frames_dir.glob("*.jpg"))
    samples_dir.mkdir(parents=True, exist_ok=True)
    if not files:
        return []
    idxs = sorted({int(round(i * (len(files) - 1) / max(1, n - 1))) for i in range(n)})
    names = []
    for k, i in enumerate(idxs):
        img = cv2.imread(str(files[i]))
        if img is None:
            continue
        s = width / img.shape[1]
        img = cv2.resize(img, (width, max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
        name = f"sample_{k:02d}.jpg"
        cv2.imwrite(str(samples_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        names.append(name)
    return names


def assess(info: dict, stats: dict, overlap: dict) -> dict:
    """Plain-language suitability notes. Never claims 3D accuracy."""
    notes, level = [], "ok"
    if info["duration"] < 20:
        notes.append("Very short clip; 60-120 s of slow movement gives more viewpoints.")
        level = "warn"
    if stats["kept"] < 30:
        notes.append(f"Only {stats['kept']} usable frames; reconstruction usually needs 50+ well-overlapping views.")
        level = "warn"
    if stats["blurry_pct"] > 25:
        notes.append("Many blurry frames; fly/walk slower or use a faster shutter.")
        level = "warn"
    if stats["duplicate_pct"] > 40:
        notes.append("Many near-duplicate frames; camera barely moved (translation is needed for 3D).")
        level = "warn"
    v = overlap.get("verdict")
    if v == "poor_overlap":
        notes.append("Consecutive frames share very few features: cuts, rotation-only motion or screen recordings do not reconstruct.")
        level = "bad"
    elif v == "weak_overlap":
        notes.append("Overlap between frames is weak; move more slowly with consistent viewpoints.")
        level = "warn" if level == "ok" else level
    if info["width"] < info["height"]:
        notes.append("Portrait video detected; landscape footage from a real camera is preferred.")
    if not notes:
        notes.append("Footage statistics look reasonable. This does not guarantee a good 3D reconstruction.")
    return {"level": level, "notes": notes}
