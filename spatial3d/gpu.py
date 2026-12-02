"""GPU placement: which GPU work goes where.

Policy (user preference): all GPU work runs on ONE chosen card - by default the
**Radeon AI PRO R9700** - so the RX 9070 XT that drives the display stays free for games such as
Liftoff. Override with SPATIAL3D_GPU=<part of the adapter name>, or SPATIAL3D_GPU=cpu to use no GPU.
Every GPU path has a CPU fallback, so a missing or renamed card never breaks a job.

Each API numbers the cards differently, so the card is looked up *by name* in each:
  * Vulkan / WebGPU (Brush)  -> CUBECL_WGPU_DEFAULT_DEVICE=DiscreteGpu(<index among discrete GPUs>)
                                (verified: WGPU_ADAPTER_NAME is ignored by Brush v0.3.0)
  * DirectX (FFmpeg)          -> -hwaccel d3d11va -hwaccel_device <DXGI index> for decoding,
                                h264_amf on that adapter for encoding

What runs on the chosen GPU and why (all measured, see ARCHITECTURE.md section 12):
  Brush splat training         GPU-only engine
  FFmpeg frame extraction      4K60 HEVC: 15.2 s -> 4.6 s, 7x less CPU, bit-identical frames
  Liftoff window video encode  less CPU while gaming, 3x smaller files
Deliberately left on the CPU: COLMAP (GPU SIFT needs CUDA/OpenGL, CPU already 1.3 s / 60 frames),
OpenMVS (GPU build is CUDA-only), the tracker (OpenCV GPU decode was slower and not pixel-identical),
RL training (no AMD PyTorch GPU build for this Python; ~20 k-parameter network).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from functools import lru_cache

from . import tools

DEFAULT_GPU = "R9700"


def preferred() -> str | None:
    v = os.environ.get("SPATIAL3D_GPU", DEFAULT_GPU).strip()
    return None if v.lower() in ("", "cpu", "none", "off", "0") else v


def _quiet() -> dict:
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


# ------------------------------------------------------------------ enumeration
def parse_vulkaninfo(text: str) -> list[dict]:
    """[{'index', 'name', 'type'}] from `vulkaninfo --summary` output, in Vulkan enumeration order."""
    devs, cur = [], None
    for line in text.splitlines():
        m = re.match(r"^GPU(\d+):", line.strip())
        if m:
            cur = {"index": int(m.group(1)), "name": "", "type": ""}
            devs.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"^\s*deviceName\s*=\s*(.+)$", line)
        if m:
            cur["name"] = m.group(1).strip()
        m = re.match(r"^\s*deviceType\s*=\s*PHYSICAL_DEVICE_TYPE_(\w+)", line)
        if m:
            cur["type"] = m.group(1).lower()
    return devs


@lru_cache(maxsize=1)
def vulkan_devices() -> tuple:
    exe = shutil.which("vulkaninfo") or shutil.which("vulkaninfoSDK")
    if not exe:
        return ()
    try:
        out = subprocess.run([exe, "--summary"], capture_output=True, text=True, timeout=20, **_quiet()).stdout
    except Exception:  # noqa: BLE001
        return ()
    return tuple(tuple(sorted(d.items())) for d in parse_vulkaninfo(out))


def _vk() -> list[dict]:
    return [dict(d) for d in vulkan_devices()]


def parse_ffmpeg_adapter(text: str) -> str | None:
    m = re.search(r"Using device [0-9a-f]{4}:[0-9a-f]{4} \((.+)\)\.?[ \t]*$", text, re.M)   # names may contain "(TM)"
    return m.group(1).strip() if m else None


@lru_cache(maxsize=1)
def dxgi_adapters() -> tuple:
    """(index, name) of DirectX adapters as FFmpeg's d3d11va sees them."""
    ff = tools.find("ffmpeg")
    if not ff or os.name != "nt":
        return ()
    out = []
    for i in range(8):
        try:
            r = subprocess.run([ff, "-hide_banner", "-v", "verbose", "-init_hw_device", f"d3d11va=x:{i}",
                                "-f", "lavfi", "-i", "nullsrc=s=16x16:d=0.04", "-f", "null", "-"],
                               capture_output=True, text=True, timeout=20, **_quiet())
        except Exception:  # noqa: BLE001
            break
        name = parse_ffmpeg_adapter(r.stderr)
        if r.returncode != 0 or not name:
            break
        out.append((i, name))
    return tuple(out)


def _match(name: str, want: str) -> bool:
    return want.lower().replace(" ", "") in name.lower().replace(" ", "")


# ------------------------------------------------------------------ assignments
def brush_env(devs: list[dict] | None = None, want: str | None = "__default__") -> dict:
    """Environment that makes Brush (CubeCL/wgpu) train on the chosen GPU. Empty = Brush's default."""
    want = preferred() if want == "__default__" else want
    if not want:
        return {}
    devs = _vk() if devs is None else devs
    discrete = [d for d in devs if d.get("type") == "discrete_gpu"]
    for k, d in enumerate(discrete):
        if _match(d["name"], want):
            return {"CUBECL_WGPU_DEFAULT_DEVICE": f"DiscreteGpu({k})"}
    for k, d in enumerate([d for d in devs if d.get("type") == "integrated_gpu"]):
        if _match(d["name"], want):
            return {"CUBECL_WGPU_DEFAULT_DEVICE": f"IntegratedGpu({k})"}
    return {}


def dxgi_index(adapters: list | tuple | None = None, want: str | None = "__default__") -> int | None:
    want = preferred() if want == "__default__" else want
    if not want:
        return None
    for i, name in (dxgi_adapters() if adapters is None else adapters):
        if _match(name, want):
            return int(i)
    return None


def ffmpeg_decode_args() -> list[str]:
    """Hardware decoding on the chosen GPU. FFmpeg falls back to software by itself for codecs the
    GPU can't decode (e.g. MPEG-4 Part 2), so these flags are safe for any input."""
    i = dxgi_index()
    return ["-hwaccel", "d3d11va", "-hwaccel_device", str(i)] if i is not None else []


def ffmpeg_amf_encode_args(device: str = "gpu0") -> tuple[list[str], list[str], list[str]] | None:
    """(input-side args, filter chain, encoder args) for H.264 on the chosen GPU's AMF encoder."""
    i = dxgi_index()
    if i is None:
        return None
    return (["-init_hw_device", f"d3d11va={device}:{i}", "-filter_hw_device", device],
            ["format=nv12", "hwupload"],
            ["-c:v", "h264_amf", "-rc", "cqp", "-qp_i", "22", "-qp_p", "24"])


def status() -> dict:
    vk, dx = _vk(), list(dxgi_adapters())
    be = brush_env(vk)
    di = dxgi_index(dx)
    want = preferred()
    chosen = next((n for _, n in dx if want and _match(n, want)), None) or \
        next((d["name"] for d in vk if want and _match(d["name"], want)), None)
    return {
        "preferred": want, "found": chosen,
        "vulkan": vk, "directx": [{"index": i, "name": n} for i, n in dx],
        "assignments": [
            {"task": "Brush (Gaussian splats)", "device": chosen if be else "Brush default GPU", "how": be or None},
            {"task": "FFmpeg frame extraction (decode)", "device": chosen if di is not None else "CPU",
             "how": f"d3d11va adapter {di}" if di is not None else None},
            {"task": "Liftoff window video (encode)", "device": chosen if di is not None else "CPU (libx264)",
             "how": f"h264_amf on adapter {di}" if di is not None else None},
            {"task": "COLMAP, OpenMVS, tracking, RL training, previews", "device": "CPU", "how": "by design (measured)"},
        ],
    }
