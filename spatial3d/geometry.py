"""COLMAP text-model parsing, camera trajectories, PLY I/O and scene export."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


# ------------------------------------------------------------- rotations
def quat_to_rot(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    n = np.linalg.norm(q)
    if n == 0:
        return np.eye(3)
    qw, qx, qy, qz = q / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def camera_center(qvec, tvec) -> np.ndarray:
    """World-space camera center C = -R^T t for COLMAP's world-to-camera pose."""
    R = quat_to_rot(*qvec)
    return -R.T @ np.asarray(tvec, dtype=np.float64)


def camera_forward(qvec) -> np.ndarray:
    """World-space viewing direction (camera +Z axis)."""
    R = quat_to_rot(*qvec)
    return R.T @ np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------- COLMAP text
def parse_cameras_txt(path: str | Path) -> dict[int, dict]:
    cams: dict[int, dict] = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        cams[int(p[0])] = {"model": p[1], "width": int(p[2]), "height": int(p[3]),
                           "params": [float(x) for x in p[4:]]}
    return cams


def parse_images_txt(path: str | Path) -> list[dict]:
    """images.txt has two lines per image; the second (2D points) is skipped."""
    lines = [l for l in Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
             if not l.startswith("#")]
    imgs = []
    for i in range(0, len(lines) - 1, 2):
        p = lines[i].split()
        if len(p) < 10:
            continue
        q = [float(x) for x in p[1:5]]
        t = [float(x) for x in p[5:8]]
        imgs.append({
            "id": int(p[0]), "qvec": q, "tvec": t, "camera_id": int(p[8]), "name": p[9],
            "center": camera_center(q, t).tolist(),
            "forward": camera_forward(q).tolist(),
        })
    return imgs


def parse_points3d_txt(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz, rgb, err = [], [], []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 8:
            continue
        xyz.append((float(p[1]), float(p[2]), float(p[3])))
        rgb.append((int(p[4]), int(p[5]), int(p[6])))
        err.append(float(p[7]))
    return (np.array(xyz, dtype=np.float32).reshape(-1, 3),
            np.array(rgb, dtype=np.uint8).reshape(-1, 3),
            np.array(err, dtype=np.float32))


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def trajectory(images: list[dict]) -> list[dict]:
    """Camera path ordered by frame filename (== capture order)."""
    ordered = sorted(images, key=lambda im: natural_key(im["name"]))
    path = []
    prev = None
    length = 0.0
    for im in ordered:
        c = np.array(im["center"])
        if prev is not None:
            length += float(np.linalg.norm(c - prev))
        prev = c
        path.append({"name": im["name"], "center": im["center"], "forward": im["forward"]})
    return path


def path_length(path: list[dict]) -> float:
    pts = np.array([p["center"] for p in path]) if path else np.zeros((0, 3))
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


# -------------------------------------------------------------------- PLY
def write_ply(path: str | Path, xyz: np.ndarray, rgb: np.ndarray | None = None) -> None:
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    n = len(xyz)
    has_rgb = rgb is not None and len(rgb) == n
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}",
              "property float x", "property float y", "property float z"]
    if has_rgb:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    header += ["end_header"]
    dtype = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if has_rgb:
        dtype += [("r", "u1"), ("g", "u1"), ("b", "u1")]
    arr = np.empty(n, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if has_rgb:
        rgb = np.asarray(rgb, dtype=np.uint8)
        arr["r"], arr["g"], arr["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        f.write(arr.tobytes())


def read_ply_points(path: str | Path, max_points: int | None = None):
    """Read xyz(+rgb) from binary_little_endian or ascii PLY (vertex element only)."""
    with open(path, "rb") as f:
        props, count, fmt, element = [], 0, None, None
        first = f.readline().strip()
        if first != b"ply":
            raise ValueError("Not a PLY file")
        while True:
            line = f.readline()
            if not line:
                raise ValueError("Truncated PLY header")
            tok = line.decode("ascii", "replace").split()
            if not tok:
                continue
            if tok[0] == "format":
                fmt = tok[1]
            elif tok[0] == "element":
                element = tok[1]
                if element == "vertex":
                    count = int(tok[2])
            elif tok[0] == "property" and element == "vertex":
                # ("list", count_type, item_type) entries are variable-length (OpenMVS view lists)
                props.append((tok[4], ("list", tok[2], tok[3])) if tok[1] == "list" else (tok[2], tok[1]))
            elif tok[0] == "end_header":
                break
        tmap = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1",
                "int8": "i1", "int16": "<i2", "uint16": "<u2", "int32": "<i4", "uint32": "<u4",
                "char": "i1", "int": "<i4", "uint": "<u4", "short": "<i2", "ushort": "<u2"}
        if fmt == "binary_little_endian":
            fixed = [(n, t) for n, t in props if not isinstance(t, tuple)]
            lists = [t for _, t in props if isinstance(t, tuple)]
            dt = np.dtype([(n, tmap[t]) for n, t in fixed])
            if not lists:
                data = np.frombuffer(f.read(dt.itemsize * count), dtype=dt, count=count)
            else:
                first_list = next(i for i, (_, t) in enumerate(props) if isinstance(t, tuple))
                if any(not isinstance(t, tuple) for _, t in props[first_list:]):
                    raise ValueError("PLY with scalar properties after a list property is not supported")
                buf = np.frombuffer(f.read(), dtype=np.uint8)
                fs = dt.itemsize
                cnt = [(np.dtype(tmap[c]).itemsize, np.dtype(tmap[c]), np.dtype(tmap[it]).itemsize) for _, c, it in lists]
                starts = np.empty(count, dtype=np.int64)
                off = 0
                for i in range(count):                      # walk variable-length records
                    starts[i] = off
                    off += fs
                    for csz, cdt, isz in cnt:
                        n = int(buf[off]) if csz == 1 else int(buf[off:off + csz].view(cdt)[0])
                        off += csz + n * isz
                data = buf[starts[:, None] + np.arange(fs)].copy().view(dt).reshape(count)
            xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)
            rgb = None
            names = data.dtype.names
            if all(c in names for c in ("red", "green", "blue")):
                rgb = np.stack([data["red"], data["green"], data["blue"]], axis=1).astype(np.uint8)
            elif all(c in names for c in ("f_dc_0", "f_dc_1", "f_dc_2")):
                # Gaussian splat: colour = SH degree-0 term; drop nearly transparent splats
                dc = np.stack([data["f_dc_0"], data["f_dc_1"], data["f_dc_2"]], axis=1).astype(np.float32)
                rgb = np.clip((0.5 + 0.28209479 * dc) * 255.0, 0, 255).astype(np.uint8)
                if "opacity" in names:
                    keep = 1.0 / (1.0 + np.exp(-data["opacity"].astype(np.float32))) > 0.25
                    xyz, rgb = xyz[keep], rgb[keep]
        elif fmt == "ascii":
            rows = [f.readline().split() for _ in range(count)]
            names = [n for n, _ in props]
            arr = np.array(rows, dtype=np.float64)
            xyz = arr[:, [names.index("x"), names.index("y"), names.index("z")]].astype(np.float32)
            rgb = None
            if "red" in names:
                rgb = arr[:, [names.index("red"), names.index("green"), names.index("blue")]].astype(np.uint8)
        else:
            raise ValueError(f"Unsupported PLY format: {fmt}")
    if max_points and len(xyz) > max_points:
        idx = np.random.default_rng(0).choice(len(xyz), max_points, replace=False)
        xyz = xyz[idx]
        rgb = rgb[idx] if rgb is not None else None
    return xyz, rgb


# ------------------------------------------------------------ scene.json
def robust_bounds(xyz: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> dict:
    if len(xyz) == 0:
        return {"min": [0, 0, 0], "max": [1, 1, 1], "center": [0.5, 0.5, 0.5], "radius": 1.0}
    mn = np.percentile(xyz, lo, axis=0)
    mx = np.percentile(xyz, hi, axis=0)
    c = (mn + mx) / 2
    r = float(np.linalg.norm(mx - mn) / 2) or 1.0
    return {"min": mn.tolist(), "max": mx.tolist(), "center": c.tolist(), "radius": r}


def build_scene(xyz: np.ndarray, rgb: np.ndarray, err: np.ndarray, images: list[dict],
                cameras: dict[int, dict], *, max_points: int = 150_000,
                max_reproj_error: float = 4.0) -> dict:
    """Compact scene description for the browser viewer."""
    if len(err) == len(xyz) and len(xyz):
        keep = err <= max_reproj_error
        xyz, rgb = xyz[keep], rgb[keep]
    total = len(xyz)
    if total > max_points:
        idx = np.random.default_rng(0).choice(total, max_points, replace=False)
        xyz, rgb = xyz[idx], rgb[idx]
    path = trajectory(images)
    return {
        "units": "arbitrary (monocular SfM scale; not metric)",
        "point_count": int(total),
        "shown_points": int(len(xyz)),
        "registered_images": len(images),
        "cameras": {str(k): {"model": v["model"], "width": v["width"], "height": v["height"]}
                    for k, v in cameras.items()},
        "bounds": robust_bounds(xyz),
        "path_length": path_length(path),
        "trajectory": path,
        "positions": np.round(xyz, 4).reshape(-1).tolist(),
        "colors": rgb.reshape(-1).tolist(),
    }


def preview_scene(ply: str | Path, sparse_scene: dict, kind: str, max_points: int = 250_000) -> dict:
    """Viewer scene for a dense / splat PLY, sharing the camera path of the sparse model."""
    xyz, rgb = read_ply_points(ply)
    total = len(xyz)
    if rgb is None:
        rgb = np.full((total, 3), 200, np.uint8)
    if total > max_points:
        idx = np.random.default_rng(0).choice(total, max_points, replace=False)
        xyz, rgb = xyz[idx], rgb[idx]
    return {**{k: sparse_scene[k] for k in ("units", "registered_images", "cameras", "trajectory", "path_length")},
            "kind": kind, "point_count": int(total), "shown_points": int(len(xyz)),
            "bounds": sparse_scene["bounds"],
            "positions": np.round(xyz, 4).reshape(-1).tolist(), "colors": rgb.reshape(-1).tolist()}


def write_scene(path: str | Path, scene: dict) -> None:
    Path(path).write_text(json.dumps(scene, separators=(",", ":")), encoding="utf-8")


def project_ortho(xyz: np.ndarray, axes: tuple[int, int]) -> np.ndarray:
    """Orthographic projection onto two world axes (0=X,1=Y,2=Z)."""
    return np.asarray(xyz)[:, list(axes)]
