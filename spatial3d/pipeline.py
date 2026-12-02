"""Mode-specific processing pipelines executed by the worker."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from . import config, engines, geometry, tools, video
from .jobs import JobStore
from .runner import CancelToken, StepFailed


class Ctx:
    """Progress/log helper handed to every stage."""

    def __init__(self, store: JobStore, job: dict, token: CancelToken) -> None:
        self.store, self.job, self.token = store, job, token
        self.id = job["id"]
        self.dir = store.job_dir(self.id)
        self.out = store.out_dir(self.id)
        self.out.mkdir(parents=True, exist_ok=True)
        self._lo, self._hi = 0.0, 1.0

    def log(self, msg: str) -> None:
        self.store.log(self.id, msg)

    def span(self, lo: float, hi: float) -> None:
        self._lo, self._hi = lo, hi

    def progress(self, frac: float, stage: str) -> None:
        self.token.check()
        p = self._lo + (self._hi - self._lo) * max(0.0, min(1.0, frac))
        self.log(f"== {stage} ({p * 100:.0f}%)")
        self.store.update(self.id, stage=stage, progress=round(p, 3))


REQUESTED_OUTPUTS = {
    "tour": ["gaussian.ply"],
    "mesh": ["dense.ply", "mesh.ply", "textured_mesh.zip"],
    "complete": ["gaussian.ply", "dense.ply", "mesh.ply", "textured_mesh.zip"],
}


class Stages:
    """Manifest of finished stages (job_dir/stages.json) so Retry can resume. A stage is reused only
    if its input key (source file + the parameters it depends on) matches AND its outputs still exist."""

    def __init__(self, ctx: "Ctx", resume: bool) -> None:
        self.path = ctx.dir / "stages.json"
        self.ctx, self.resume = ctx, resume
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8")) if resume else {}
        except Exception:  # noqa: BLE001
            self.data = {}
        if not resume and self.path.exists():
            self.path.unlink()

    @staticmethod
    def key(*parts) -> str:
        import hashlib
        return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def reuse(self, name: str, key: str, files: list[Path]) -> dict | None:
        s = self.data.get(name)
        if not (self.resume and s and s.get("key") == key and all(Path(f).exists() for f in files)):
            return None
        self.ctx.log(f"Retry: reusing finished stage '{name}'")
        return s.get("data", {})

    def done(self, name: str, key: str, data: dict | None = None) -> None:
        self.data[name] = {"key": key, "data": data or {}, "at": time.time()}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, default=str), encoding="utf-8")
        tmp.replace(self.path)


def run_job(store: JobStore, job: dict, token: CancelToken) -> dict:
    ctx = Ctx(store, job, token)
    mode, params = job["mode"], job["params"]
    status = tools.detect()
    missing = tools.missing_for(config.MODES[mode]["needs"], status)
    if missing:
        raise StepFailed("Missing engines: " + ", ".join(missing))
    preset = config.PRESETS[job["quality"]]
    summary: dict = {"mode": mode, "quality": job["quality"]}

    if mode == "track":
        return run_tracking(ctx, Path(job["source"]), params)
    if mode == "train":
        return run_training(ctx, store, params)

    stages = Stages(ctx, bool(job.get("resume")))
    src = Path(job["source"])
    # Frames + COLMAP + undistorted images + engine work dirs need a multiple of the video size.
    need = max(3 << 30, 4 * (src.stat().st_size if src.exists() else 0))
    free = shutil.disk_usage(ctx.dir).free
    if free < need:
        raise StepFailed(f"Not enough free disk space: {free / 2**30:.1f} GiB free on the data drive, about "
                         f"{need / 2**30:.1f} GiB needed for this job. Free space (or delete old projects) and Retry.")
    src_id = [src.name, src.stat().st_size if src.exists() else 0, int(src.stat().st_mtime) if src.exists() else 0]

    # ---- 1. preprocessing (all modes)
    ctx.span(0.0, 0.25 if mode != "footage" else 0.95)
    k_pre = Stages.key(src_id, preset, {k: params.get(k) for k in ("blur_threshold", "dup_threshold", "max_frames", "max_dim", "fps")})
    frames_dir = ctx.dir / "frames"
    got = stages.reuse("preprocess", k_pre, [frames_dir, ctx.out / "report.json"])
    if got is not None:
        report = {"summary": got["summary"], "stats": {"kept": got["kept"]}}
    else:
        frames_dir, report = preprocess(ctx, src, preset, params)
        stages.done("preprocess", k_pre, {"summary": report["summary"], "kept": report["stats"]["kept"]})
    summary.update(report["summary"])
    if mode == "footage":
        ctx.span(0.95, 1.0)
        ctx.progress(1.0, "Writing report")
        return {**summary, "outcome": "complete"}

    if report["stats"]["kept"] < 8:
        raise StepFailed(
            f"Only {report['stats']['kept']} usable frames after filtering - too few for "
            "reconstruction. Try a lower blur threshold, more footage or a higher quality preset.")

    # ---- 2. COLMAP sparse
    ctx.span(0.25, 0.6 if mode in ("tour", "mesh", "complete") else 0.95)
    work = ctx.dir / "colmap"
    k_sfm = Stages.key(k_pre, {k: params.get(k) for k in ("camera_model", "matcher", "overlap")})
    got = stages.reuse("colmap", k_sfm, [ctx.out / "scene.json", ctx.out / "sparse.ply"])
    if got is not None and Path(got["best"]).exists():
        best, sparse_summary = Path(got["best"]), got["sparse_summary"]
    else:
        best = engines.colmap_sparse(
            frames_dir, work, camera_model=params["camera_model"], matcher=params["matcher"],
            overlap=params["overlap"], log=ctx.log, token=token, progress=ctx.progress)
        sparse_summary = export_sparse(ctx, work / "txt" / best.name)
        stages.done("colmap", k_sfm, {"best": str(best), "sparse_summary": sparse_summary})
    summary.update(sparse_summary)
    if mode in ("pointcloud", "layout"):
        ctx.span(0.95, 1.0)
        ctx.progress(1.0, "Finalizing")
        return {**summary, "outcome": "complete"}

    # ---- 3. undistortion
    ctx.span(0.6, 0.65)
    ctx.progress(0.0, "Undistorting images")
    k_und = Stages.key(k_sfm, preset["max_dim"])
    got = stages.reuse("undistort", k_und, [ctx.dir / "undistorted" / "images"])
    if got is not None:
        und = Path(got["und"])
    else:
        und = engines.colmap_undistort(frames_dir, best, ctx.dir / "undistorted", preset["max_dim"], ctx.log, token)
        stages.done("undistort", k_und, {"und": str(und)})

    want_splat = mode in ("tour", "complete")
    want_mesh = mode in ("mesh", "complete")
    failures: dict[str, str] = {}

    # ---- 4a. Gaussian splats
    if want_splat:
        ctx.span(0.65, 0.95 if not want_mesh else 0.8)
        k_br = Stages.key(k_und, params.get("iterations") or preset["iterations"], preset["splat_limit"])
        if stages.reuse("brush", k_br, [ctx.out / "gaussian.ply"]) is None:
            try:
                ctx.progress(0.0, "Preparing Brush dataset")
                ds = engines.prepare_brush_dataset(und, ctx.dir / "brush_dataset")
                ctx.progress(0.05, "Training Gaussian splats (Brush)")
                ply = engines.brush_train(ds, ctx.dir / "brush_out",
                                          iterations=params.get("iterations") or preset["iterations"],
                                          splat_limit=preset["splat_limit"], log=ctx.log, token=token)
                shutil.copy2(ply, ctx.out / "gaussian.ply")
                stages.done("brush", k_br)
            except StepFailed as e:
                failures["gaussian.ply"] = f"Brush failed: {e}"
                ctx.log(f"Gaussian branch failed{', continuing with mesh' if want_mesh else ''}: {e}")
        summary["gaussian_ply"] = "gaussian.ply" if (ctx.out / "gaussian.ply").exists() else None

    # ---- 4b. Textured mesh
    if want_mesh:
        ctx.span(0.8 if want_splat else 0.65, 0.98)
        k_mv = Stages.key(k_und)
        mesh_files = [ctx.out / f for f in ("dense.ply", "mesh.ply", "textured_mesh.zip")]
        if stages.reuse("openmvs", k_mv, mesh_files) is None:
            try:
                res = engines.openmvs_mesh(und, ctx.dir / "openmvs", log=ctx.log, token=token,
                                           progress=ctx.progress)
            except StepFailed as e:
                res = {"error": str(e)}
                ctx.log(f"Mesh branch failed: {e}")
            for key, fname in (("dense", "dense.ply"), ("mesh", "mesh.ply"), ("textured_zip", "textured_mesh.zip")):
                if res.get(key):
                    shutil.copy2(res[key], ctx.out / fname)
            for fname in ("dense.ply", "mesh.ply", "textured_mesh.zip"):
                if not (ctx.out / fname).exists():
                    failures[fname] = res.get("texture_error") if fname == "textured_mesh.zip" and res.get("texture_error") \
                        else f"OpenMVS failed: {res.get('error', 'step did not produce this file')}"
            if all(f.exists() for f in mesh_files):
                stages.done("openmvs", k_mv)
        for fname in ("dense.ply", "mesh.ply", "textured_mesh.zip"):
            summary[fname] = fname if (ctx.out / fname).exists() else None

    requested = REQUESTED_OUTPUTS[mode]
    outputs = {f: ("ok" if (ctx.out / f).exists() else failures.get(f, "not produced")) for f in requested}
    summary["outputs"] = outputs
    if not any(v == "ok" for v in outputs.values()):
        raise StepFailed("None of the requested outputs were produced: " +
                         "; ".join(f"{k}: {v}" for k, v in outputs.items()) +
                         ". The sparse model and earlier files are kept; use Retry.")
    summary["outcome"] = "complete" if all(v == "ok" for v in outputs.values()) else "partial"
    ctx.span(0.98, 1.0)
    ctx.progress(0.0, "Building browser previews")
    _write_previews(ctx, summary)
    ctx.progress(1.0, "Finalizing")
    return summary


def _write_previews(ctx: Ctx, summary: dict) -> None:
    """Down-sampled dense-cloud / splat-centre scenes so the browser can show the full 3D map,
    not only the sparse SfM points. Failures here never fail the job."""
    try:
        sparse = json.loads((ctx.out / "scene.json").read_text(encoding="utf-8"))
    except Exception:
        return
    for src, dst, kind in (("dense.ply", "scene_dense.json", "dense"), ("gaussian.ply", "scene_splat.json", "splat")):
        p = ctx.out / src
        if not p.is_file():
            continue
        try:
            sc = geometry.preview_scene(p, sparse, kind)
            geometry.write_scene(ctx.out / dst, sc)
            summary[f"{kind}_points"] = sc["point_count"]
            ctx.log(f"Preview {dst}: {sc['shown_points']:,} of {sc['point_count']:,} points")
        except Exception as e:  # noqa: BLE001
            ctx.log(f"Preview for {src} skipped: {e}")


# --------------------------------------------------------------------------
def run_tracking(ctx: Ctx, source: Path, params: dict) -> dict:
    """Passive target tracking + relative-motion analysis (see spatial3d.tracking)."""
    from . import tracking, tracking_render
    t = params["track"]
    prm = tracking.TrackParams(
        box=tuple(t["box"]), t0=t["t0"], t1=t.get("t1"), size_m=t["size_m"], hfov_deg=t["hfov_deg"],
        horizon_s=t["horizon_s"], crop=t["crop"], proc_side=t["proc_side"], render=t["render"],
        keyframes=tuple(tuple(k) for k in t.get("keyframes", [])), pred_model=t.get("pred_model", "cv"))
    ctx.span(0.0, 0.85 if prm.render else 0.97)
    ctx.progress(0.0, "Analysing video layout")
    summary = tracking.run(source, prm, ctx.out, log=ctx.log, token=ctx.token, progress=ctx.progress)
    ctx.log("Track summary: " + json.dumps(summary))
    if prm.render:
        ctx.span(0.85, 0.99)
        ctx.progress(0.0, "Rendering annotated video")
        tracking_render.render(source, ctx.out / "track.json", ctx.out / "annotated.mp4",
                               log=ctx.log, token=ctx.token, progress=ctx.progress)
    ctx.span(0.99, 1.0)
    ctx.progress(1.0, "Finalizing")
    return {"mode": "track", **summary}


# --------------------------------------------------------------------------
def run_training(ctx: Ctx, store: JobStore, params: dict) -> dict:
    """RL training runs in a child process (cancellable, never blocks the API)."""
    import sys
    from . import runner
    t = params["train"]
    cfg_file = ctx.dir / "train_config.json"
    cfg_file.write_text(json.dumps(t["config"]), encoding="utf-8")
    cmd = [sys.executable, "-m", "spatial3d.fpv.train", "--out", str(ctx.out), "--config", str(cfg_file),
           "--flights-root", str(store.dir / "flights"), "--flights", ",".join(t.get("flights", []))]
    ctx.span(0.0, 0.98)
    ctx.progress(0.0, "Starting PPO training")
    last = [0.0]

    def log(line: str) -> None:
        if "@@PROGRESS" in line:
            try:
                _, frac, msg = line.split("@@PROGRESS", 1)[1].strip().split(" ", 2)
                if time.time() - last[0] > 1.0:
                    last[0] = time.time()
                    ctx.store.update(ctx.id, stage="Training: " + msg[:90], progress=round(float(frac) * 0.98, 3))
            except Exception:
                pass
            return
        ctx.log(line)

    runner.run(cmd, log=log, token=ctx.token, cwd=config.ROOT, env={"PYTHONUNBUFFERED": "1"}, name="train")
    summ_path = ctx.out / "summary.json"
    if not (ctx.out / "policy.json").is_file() or not summ_path.is_file():
        raise StepFailed("Training finished without producing a policy.")
    s = json.loads(summ_path.read_text(encoding="utf-8"))
    ctx.progress(1.0, "Finalizing")
    return {"mode": "train", "eval": s["eval"], "baseline_hover": s["baseline_hover"],
            "env_steps": s["env_steps"], "train_seconds": s["train_seconds"], "bc": s.get("bc"),
            "imitation_flights": len(t.get("flights", []))}


# --------------------------------------------------------------------------
def preprocess(ctx: Ctx, source: Path, preset: dict, params: dict) -> tuple[Path, dict]:
    ctx.progress(0.0, "Probing video")
    info = video.probe(source)
    ctx.log(f"Video: {info['duration']:.1f}s {info['width']}x{info['height']} "
            f"{info['fps']:.2f}fps codec={info['codec']} (via {info['backend']})")
    max_frames = params.get("max_frames") or preset["max_frames"]
    max_dim = params.get("max_dim") or preset["max_dim"]
    fps = video.plan_sampling(info["duration"], preset, max_frames, params.get("fps"))
    ctx.log(f"Sampling at {fps:.3f} fps (preset {preset['fps']} fps, budget {max_frames} frames)")

    ctx.progress(0.15, "Extracting frames")
    raw = ctx.dir / "frames_raw"
    frames = video.extract_frames(source, raw, fps=fps, max_dim=max_dim, info=info,
                                  log=ctx.log, token=ctx.token, hard_cap=int(max_frames * 1.2) + 5)
    ctx.log(f"Extracted {len(frames)} frames")
    if not frames:
        raise StepFailed("No frames could be extracted from the video.")

    ctx.progress(0.55, "Filtering blur and duplicates")
    keep = ctx.dir / "frames"
    stats = video.filter_frames(frames, keep, token=ctx.token,
                                blur_threshold=params["blur_threshold"],
                                dup_threshold=params["dup_threshold"])
    # respect the frame budget if the hard cap overshoot kept too many
    kept_files = sorted(keep.glob("*.jpg"))
    if len(kept_files) > max_frames:
        step = len(kept_files) / max_frames
        keepset = {kept_files[int(i * step)].name for i in range(max_frames)}
        for f in kept_files:
            if f.name not in keepset:
                f.unlink()
        for i, f in enumerate(sorted(keep.glob("*.jpg")), 1):
            f.rename(keep / f"tmp_{i:05d}.jpg")
        for i, f in enumerate(sorted(keep.glob("tmp_*.jpg")), 1):
            f.rename(keep / f"{i:05d}.jpg")
        stats["kept"] = max_frames
        stats["kept_pct"] = round(100 * max_frames / max(1, stats["extracted"]), 1)
        ctx.log(f"Trimmed kept frames to budget of {max_frames}")
    ctx.log(f"Kept {stats['kept']} / {stats['extracted']} frames "
            f"(blurry {stats['blurry']}, duplicates {stats['duplicates']})")

    ctx.progress(0.8, "Estimating frame overlap")
    overlap = video.motion_overlap_hint(keep)
    samples = video.make_samples(keep, ctx.out / "samples")
    assessment = video.assess(info, stats, overlap)
    # free the raw frames; kept frames stay for COLMAP
    shutil.rmtree(raw, ignore_errors=True)

    report = {
        "video": {**info, "file": source.name},
        "sampling": {"fps": round(fps, 4), "max_frames": max_frames, "max_dim": max_dim},
        "stats": {k: v for k, v in stats.items() if k != "frames"},
        "overlap": overlap, "assessment": assessment, "samples": samples,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "disclaimer": "Frame statistics do not establish 3D reconstruction quality or accuracy.",
    }
    (ctx.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (ctx.out / "frame_table.json").write_text(json.dumps(stats["frames"]), encoding="utf-8")
    summary = {
        "duration_s": round(info["duration"], 2), "width": info["width"], "height": info["height"],
        "extracted_frames": stats["extracted"], "kept_frames": stats["kept"],
        "kept_pct": stats["kept_pct"], "duplicate_pct": stats["duplicate_pct"],
        "blurry_pct": stats["blurry_pct"], "assessment": assessment["level"],
        "overlap_verdict": overlap.get("verdict"),
    }
    return keep, {"summary": summary, "stats": stats, "report": report}


def export_sparse(ctx: Ctx, txt_dir: Path) -> dict:
    """Parse COLMAP TXT model into sparse.ply + scene.json."""
    ctx.progress(0.95, "Exporting sparse model")
    cams = geometry.parse_cameras_txt(txt_dir / "cameras.txt")
    images = geometry.parse_images_txt(txt_dir / "images.txt")
    xyz, rgb, err = geometry.parse_points3d_txt(txt_dir / "points3D.txt")
    if len(images) == 0 or len(xyz) == 0:
        raise StepFailed("Sparse model is empty.")
    geometry.write_ply(ctx.out / "sparse.ply", xyz, rgb)
    scene = geometry.build_scene(xyz, rgb, err, images, cams)
    geometry.write_scene(ctx.out / "scene.json", scene)
    total = len([p for p in (ctx.out.parent / "frames").glob("*.jpg")])
    reg_rate = round(100 * len(images) / total, 1) if total else None
    return {
        "registered_images": len(images), "input_images": total,
        "registration_pct": reg_rate, "sparse_points": int(len(xyz)),
        "mean_reprojection_error": round(float(err.mean()), 3) if len(err) else None,
        "trajectory_length_arbitrary_units": round(scene["path_length"], 3),
    }
