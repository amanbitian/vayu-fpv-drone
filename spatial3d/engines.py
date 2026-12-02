"""Wrappers around COLMAP, Brush and OpenMVS command-line tools."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Callable

from . import tools
from .runner import CancelToken, StepFailed, run

Log = Callable[[str], None]


def help_text(exe: str, *args: str) -> str:
    try:
        r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=30,
                           encoding="utf-8", errors="replace")
        return (r.stdout or "") + (r.stderr or "")
    except Exception:
        return ""


def pick_flag(text: str, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in text:
            return c
    return None


# ----------------------------------------------------------------- COLMAP
def colmap_sparse(images: Path, work: Path, *, camera_model: str, matcher: str,
                  overlap: int, log: Log, token: CancelToken,
                  progress: Callable[[float, str], None]) -> Path:
    """Feature extraction -> matching -> mapper. Returns the best sparse model dir (binary)."""
    colmap = tools.find("colmap")
    if not colmap:
        raise StepFailed("COLMAP executable not found.")
    work.mkdir(parents=True, exist_ok=True)
    db = work / "database.db"
    if db.exists():
        db.unlink()
    sparse = work / "sparse"
    if sparse.exists():
        shutil.rmtree(sparse)
    sparse.mkdir()

    fe_help = help_text(colmap, "feature_extractor", "-h")
    gpu_fe = pick_flag(fe_help, ["--FeatureExtraction.use_gpu", "--SiftExtraction.use_gpu"])
    cmd = [colmap, "feature_extractor", "--database_path", db, "--image_path", images,
           "--ImageReader.single_camera", "1", "--ImageReader.camera_model", camera_model]
    if gpu_fe:
        cmd += [gpu_fe, "0"]  # CPU SIFT: no CUDA required
    progress(0.0, "COLMAP feature extraction")
    run(cmd, log=log, token=token, name="colmap")

    progress(0.3, f"COLMAP {matcher} matching")
    m_help = help_text(colmap, f"{matcher}_matcher", "-h")
    gpu_m = pick_flag(m_help, ["--FeatureMatching.use_gpu", "--SiftMatching.use_gpu"])
    cmd = [colmap, f"{matcher}_matcher", "--database_path", db]
    if gpu_m:
        cmd += [gpu_m, "0"]
    if matcher == "sequential":
        ov = pick_flag(m_help, ["--SequentialMatching.overlap"])
        if ov:
            cmd += [ov, str(overlap)]
    run(cmd, log=log, token=token, name="colmap")

    progress(0.6, "COLMAP mapping (camera poses)")
    run([colmap, "mapper", "--database_path", db, "--image_path", images,
         "--output_path", sparse], log=log, token=token, name="colmap")

    best = pick_largest_model(colmap, sparse, work / "txt", log, token)
    if best is None:
        raise StepFailed(
            "COLMAP could not register any images. The footage probably lacks overlapping "
            "viewpoints (screen recordings, cuts, rotation-only motion or textureless scenes).")
    return best


def pick_largest_model(colmap: str, sparse_dir: Path, txt_root: Path, log: Log,
                       token: CancelToken) -> Path | None:
    """Convert each sparse sub-model to TXT and return the dir with most registered images."""
    best, best_n = None, 0
    if txt_root.exists():
        shutil.rmtree(txt_root)
    for sub in sorted(p for p in sparse_dir.iterdir() if p.is_dir()):
        out = txt_root / sub.name
        out.mkdir(parents=True, exist_ok=True)
        try:
            run([colmap, "model_converter", "--input_path", sub, "--output_path", out,
                 "--output_type", "TXT"], log=log, token=token, name="colmap")
        except StepFailed:
            continue
        n = count_registered(out / "images.txt")
        log(f"Sparse model {sub.name}: {n} registered images")
        if n > best_n:
            best, best_n = sub, n
    return best


def count_registered(images_txt: Path) -> int:
    if not images_txt.exists():
        return 0
    lines = [l for l in images_txt.read_text(errors="replace").splitlines() if not l.startswith("#")]
    return len(lines) // 2


def colmap_undistort(images: Path, model: Path, out: Path, max_dim: int, log: Log,
                     token: CancelToken) -> Path:
    colmap = tools.find("colmap")
    if out.exists():
        shutil.rmtree(out)
    run([colmap, "image_undistorter", "--image_path", images, "--input_path", model,
         "--output_path", out, "--output_type", "COLMAP", "--max_image_size", str(max_dim)],
        log=log, token=token, name="colmap")
    return out


# ------------------------------------------------------------------ Brush
def _link_or_copy(src: str, dst: str) -> None:
    """Hard-link when possible (zero extra disk, instant); fall back to a normal copy."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare_brush_dataset(undistorted: Path, dest: Path) -> Path:
    """Brush reads a COLMAP dataset: <dir>/images and <dir>/sparse[/0]."""
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(undistorted / "images", dest / "images", copy_function=_link_or_copy)
    sp = undistorted / "sparse"
    target = dest / "sparse"
    if (sp / "0").is_dir():
        shutil.copytree(sp, target)
    else:
        shutil.copytree(sp, target / "0")
    return dest


def brush_train(dataset: Path, out_dir: Path, *, iterations: int, splat_limit: int,
                log: Log, token: CancelToken) -> Path:
    brush = tools.find("brush")
    if not brush:
        raise StepFailed("Brush executable not found.")
    out_dir.mkdir(parents=True, exist_ok=True)
    help_ = help_text(brush, "--help")
    cmd = [brush, str(dataset)]
    it = pick_flag(help_, ["--total-steps", "--total-train-iters", "--iterations"])
    if it:
        cmd += [it, str(iterations)]
    else:
        log("WARNING: could not detect Brush iteration flag; using Brush defaults.")
    ex = pick_flag(help_, ["--export-path"])
    if ex:
        cmd += [ex, str(out_dir)]
        ee = pick_flag(help_, ["--export-every"])
        if ee:
            cmd += [ee, str(iterations)]
    else:
        log("WARNING: Brush has no --export-path; look for exports next to the dataset.")
    ms = pick_flag(help_, ["--max-splats"])
    if ms:
        cmd += [ms, str(splat_limit)]
    from . import gpu
    genv = gpu.brush_env()
    if genv:
        log(f"Brush GPU: {gpu.preferred()} ({', '.join(f'{k}={v}' for k, v in genv.items())})")
    else:
        log("Brush GPU: preferred GPU not found (or SPATIAL3D_GPU=cpu); Brush picks its default GPU.")
    run(cmd, log=log, token=token, name="brush", env=genv)
    plys = sorted(list(out_dir.rglob("*.ply")) + list(dataset.parent.rglob("export*.ply")),
                  key=lambda p: p.stat().st_mtime)
    if not plys:
        raise StepFailed("Brush finished but no PLY export was found. Check the job log.")
    return plys[-1]


# --------------------------------------------------------------- OpenMVS
def openmvs_mesh(undistorted: Path, work: Path, *, log: Log, token: CancelToken,
                 progress: Callable[[float, str], None]) -> dict[str, Path | None]:
    """InterfaceCOLMAP -> DensifyPointCloud -> ReconstructMesh -> TextureMesh.

    Earlier outputs are preserved if a later step fails (returned via `partial`).
    """
    exe = {k: tools.find(k) for k in
           ("interfacecolmap", "densifypointcloud", "reconstructmesh", "texturemesh")}
    for k, v in exe.items():
        if not v:
            raise StepFailed(f"OpenMVS tool missing: {k}")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    res: dict[str, Path | None] = {"dense": None, "mesh": None, "textured_zip": None}

    def mvs(cmd, name):
        """OpenMVS tools log to <Tool>-*.log files rather than the console: on failure copy the tail
        of that file into the job log so the reason is visible."""
        try:
            run(cmd, log=log, token=token, cwd=work, name=name)
        except StepFailed:
            logs = sorted(work.glob(f"{name}-*.log"), key=lambda p: p.stat().st_mtime)
            if logs:
                tail = logs[-1].read_text(encoding="utf-8", errors="replace").splitlines()
                for line in [l for l in tail if "MEMORYINFO" not in l and "Quota" not in l][-12:]:
                    log(f"[{name} log] {line}")
            raise

    progress(0.0, "OpenMVS: import COLMAP")
    mvs([exe["interfacecolmap"], "-i", undistorted, "-o", "scene.mvs", "-w", work,
         "--image-folder", undistorted / "images"], "InterfaceCOLMAP")

    progress(0.2, "OpenMVS: dense point cloud")
    mvs([exe["densifypointcloud"], "scene.mvs", "-w", work], "DensifyPointCloud")
    res["dense"] = _first(work, ["scene_dense.ply", "*dense*.ply"])

    progress(0.55, "OpenMVS: mesh reconstruction")
    mvs([exe["reconstructmesh"], "scene_dense.mvs", "-w", work], "ReconstructMesh")
    res["mesh"] = _first(work, ["scene_dense_mesh.ply", "*mesh*.ply"])

    progress(0.8, "OpenMVS: texturing")
    try:
        # OpenMVS >= 2.x writes the mesh only as PLY (no scene_dense_mesh.mvs), so the mesh must be
        # passed explicitly with -m; older builds that do write the .mvs still accept this form.
        if (work / "scene_dense_mesh.mvs").exists():
            cmd = [exe["texturemesh"], "scene_dense_mesh.mvs"]
        else:
            if res["mesh"] is None:
                raise StepFailed("no mesh to texture")
            cmd = [exe["texturemesh"], "scene_dense.mvs", "-m", res["mesh"].name]
        mvs(cmd + ["-o", "textured_mesh.obj", "--export-type", "obj", "-w", work], "TextureMesh")
        files = [p for p in work.iterdir() if p.name.startswith("textured_mesh")
                 and p.suffix.lower() in (".obj", ".mtl", ".png", ".jpg")]
        if any(p.suffix.lower() == ".obj" for p in files):
            z = work / "textured_mesh.zip"
            with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
                for f in files:
                    zf.write(f, f.name)
            res["textured_zip"] = z
    except StepFailed as e:
        log(f"Texturing failed ({e}); dense and mesh outputs are preserved.")
        res["texture_error"] = f"TextureMesh failed: {e}"
    return res


def _first(folder: Path, patterns: list[str]) -> Path | None:
    for pat in patterns:
        hits = sorted(folder.glob(pat), key=lambda p: p.stat().st_mtime, reverse=True)
        if hits:
            return hits[0]
    return None


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:80] or "video"
