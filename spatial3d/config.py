"""Runtime configuration, quality presets and mapping modes."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
DATA_DIR = Path(os.environ.get("SPATIAL3D_DATA", ROOT / "data")).resolve()

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
MAX_UPLOAD_BYTES = 20 * 1024 ** 3  # 20 GiB

PRESETS: dict[str, dict] = {
    "draft": {
        "label": "Draft",
        "fps": 1.0,
        "max_frames": 200,
        "max_dim": 1280,
        "iterations": 7000,
        "splat_limit": 500_000,
        "demand": "Low",
    },
    "balanced": {
        "label": "Balanced",
        "fps": 2.0,
        "max_frames": 500,
        "max_dim": 1920,
        "iterations": 15000,
        "splat_limit": 1_500_000,
        "demand": "Medium",
    },
    "detail": {
        "label": "Detail",
        "fps": 3.0,
        "max_frames": 900,
        "max_dim": 2560,
        "iterations": 30000,
        "splat_limit": 3_000_000,
        "demand": "High",
    },
}

# Engines each mode needs (key names match spatial3d.tools.ENGINES).
MODES: dict[str, dict] = {
    "footage": {
        "label": "Footage analysis",
        "desc": "Analyze footage quality",
        "needs": ["ffmpeg_or_opencv"],
        "outputs": "JSON report, sample frames",
    },
    "pointcloud": {
        "label": "Point cloud",
        "desc": "Reconstruct 3D geometry",
        "needs": ["ffmpeg_or_opencv", "colmap"],
        "outputs": "sparse.ply, scene.json",
    },
    "tour": {
        "label": "Virtual tour",
        "desc": "Photorealistic rendering",
        "needs": ["ffmpeg_or_opencv", "colmap", "brush"],
        "outputs": "gaussian.ply",
    },
    "mesh": {
        "label": "Textured mesh",
        "desc": "Exportable 3D model",
        "needs": ["ffmpeg_or_opencv", "colmap", "interfacecolmap", "densifypointcloud",
                  "reconstructmesh", "texturemesh"],
        "outputs": "dense.ply, mesh.ply, textured_mesh.zip",
    },
    "layout": {
        "label": "Layout mapping",
        "desc": "Layout and flight path",
        "needs": ["ffmpeg_or_opencv", "colmap"],
        "outputs": "sparse.ply, scene.json (orthographic projections)",
    },
    "complete": {
        "label": "Complete scan",
        "desc": "Mesh and Gaussian splats",
        "needs": ["ffmpeg_or_opencv", "colmap", "brush", "interfacecolmap",
                  "densifypointcloud", "reconstructmesh", "texturemesh"],
        "outputs": "Both Gaussian and mesh branches",
    },
    "track": {
        "label": "Target tracking",
        "desc": "Follow a target and estimate its relative motion",
        "needs": ["ffmpeg_or_opencv"],
        "outputs": "track.json, track.csv, optional annotated MP4",
        "group": "tracking",
    },
    "train": {
        "label": "RL training",
        "desc": "Train a drone-flying policy (PPO, optional imitation warm start)",
        "needs": [],
        "outputs": "policy.json, progress.csv, summary.json",
        "group": "rl",
    },
}
for _m in MODES.values():
    _m.setdefault("group", "reconstruction")

MATCHERS = {"sequential", "exhaustive"}
CAMERA_MODELS = {"SIMPLE_RADIAL", "OPENCV", "OPENCV_FISHEYE"}

# Frame filtering defaults
BLUR_THRESHOLD_DEFAULT = 40.0     # Laplacian variance on 320x180 thumbnail
DUPLICATE_THRESHOLD_DEFAULT = 1.5  # mean abs pixel diff (0-255) vs last accepted
