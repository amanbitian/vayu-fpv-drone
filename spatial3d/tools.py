"""Detection of external engines (FFmpeg, COLMAP, Brush, OpenMVS)."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

# engine key -> (env var, candidate executable names)
ENGINES: dict[str, tuple[str, list[str]]] = {
    "ffmpeg": ("SPATIAL3D_FFMPEG", ["ffmpeg"]),
    "ffprobe": ("SPATIAL3D_FFPROBE", ["ffprobe"]),
    "colmap": ("SPATIAL3D_COLMAP", ["colmap"]),
    "brush": ("SPATIAL3D_BRUSH", ["brush", "brush_app"]),
    "interfacecolmap": ("SPATIAL3D_INTERFACECOLMAP", ["InterfaceCOLMAP"]),
    "densifypointcloud": ("SPATIAL3D_DENSIFYPOINTCLOUD", ["DensifyPointCloud"]),
    "reconstructmesh": ("SPATIAL3D_RECONSTRUCTMESH", ["ReconstructMesh"]),
    "texturemesh": ("SPATIAL3D_TEXTUREMESH", ["TextureMesh"]),
}

INSTALL_HINTS = {
    "ffmpeg": "Optional: OpenCV is used when FFmpeg is missing. Ubuntu: sudo apt install ffmpeg",
    "ffprobe": "Optional: comes with FFmpeg.",
    "colmap": "Ubuntu: sudo apt install colmap  |  https://github.com/colmap/colmap",
    "brush": "https://github.com/ArthurBrussee/brush/releases (or set SPATIAL3D_BRUSH)",
    "interfacecolmap": "OpenMVS: https://github.com/cdcseacave/openMVS",
    "densifypointcloud": "OpenMVS: https://github.com/cdcseacave/openMVS",
    "reconstructmesh": "OpenMVS: https://github.com/cdcseacave/openMVS",
    "texturemesh": "OpenMVS: https://github.com/cdcseacave/openMVS",
}


def find(engine: str) -> str | None:
    """Return absolute path of an engine executable, or None."""
    env, names = ENGINES[engine]
    override = os.environ.get(env)
    if override:
        p = Path(override)
        if p.is_file():
            return str(p)
        found = shutil.which(override)
        if found:
            return found
        return None
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return _find_local(names)


_local_cache: dict[str, str | None] = {}


def _find_local(names: list[str]) -> str | None:
    """Look inside <project>/tools/** for bundled/portable engine binaries."""
    from .config import ROOT
    base = ROOT / "tools"
    if not base.is_dir():
        return None
    for name in names:
        if name in _local_cache and (_local_cache[name] is None or Path(_local_cache[name]).is_file()):
            if _local_cache[name]:
                return _local_cache[name]
            continue
        exe = name + (".exe" if os.name == "nt" else "")
        hit = None
        for p in base.rglob(exe):
            if p.is_file() and "_downloads" not in p.parts:
                hit = str(p)
                break
        if hit is None and os.name == "nt":
            for p in base.rglob(name + ".bat"):  # COLMAP ships colmap.bat on Windows
                hit = str(p)
                break
        _local_cache[name] = hit
        if hit:
            return hit
    return None


def reset_cache() -> None:
    _local_cache.clear()


def detect() -> dict[str, dict]:
    """Status for every engine plus the virtual 'ffmpeg_or_opencv' requirement."""
    out: dict[str, dict] = {}
    for key in ENGINES:
        path = find(key)
        out[key] = {"available": path is not None, "path": path, "hint": INSTALL_HINTS[key]}
    try:
        import cv2  # noqa: F401
        cv_ok = True
    except Exception:  # pragma: no cover
        cv_ok = False
    out["ffmpeg_or_opencv"] = {
        "available": cv_ok or out["ffmpeg"]["available"],
        "path": out["ffmpeg"]["path"] or ("opencv" if cv_ok else None),
        "hint": "pip install opencv-python-headless",
    }
    return out


def missing_for(needs: list[str], status: dict[str, dict] | None = None) -> list[str]:
    status = status or detect()
    return [n for n in needs if not status.get(n, {}).get("available")]
