"""FastAPI application: REST API + static UI. Bind to loopback only."""
from __future__ import annotations

import gzip
import os
import sys
import threading
import mimetypes
import re
import shutil
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

import importlib.util
import json

import time

from . import __version__, config, liftoff, tools
from . import features as flight_features
from .flights import MAX_LOG_BYTES, MAX_VIDEO_BYTES, FlightError, FlightStore
from .fpv import dynamics as fpv_dyn
from .fpv.track import track_json as fpv_track_json
from .jobs import RETRYABLE, TERMINAL, JobStore, Worker
from .pipeline import run_job

CHUNK = 8 * 1024 * 1024
GZIP_MIN = 32 * 1024


def create_app(data_dir: Path | None = None, runner=run_job, liftoff_root: Path | None = None) -> FastAPI:
    store = JobStore(data_dir)
    worker = Worker(store, runner)
    app = FastAPI(title="Spatial3D", version=__version__)
    app.state.store, app.state.worker = store, worker
    app.router.on_shutdown.append(worker.shutdown)          # kill engine processes, mark job resumable
    app.state.liftoff_root = liftoff_root   # tests point this at a fake Liftoff folder

    # ------------------------------------------------------------ meta
    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__, "data_dir": str(store.dir)}

    @app.get("/api/config")
    def get_config():
        tools.reset_cache()
        status = tools.detect()
        modes = {}
        for k, m in config.MODES.items():
            miss = tools.missing_for(m["needs"], status)
            modes[k] = {**m, "available": not miss, "missing": miss}
        return {"version": __version__, "presets": config.PRESETS, "modes": modes,
                "rl": {"torch": importlib.util.find_spec("torch") is not None},
                "engines": status, "matchers": sorted(config.MATCHERS),
                "camera_models": sorted(config.CAMERA_MODELS),
                "defaults": {"blur_threshold": config.BLUR_THRESHOLD_DEFAULT,
                             "dup_threshold": config.DUPLICATE_THRESHOLD_DEFAULT}}

    @app.get("/api/gpu")
    def gpu_status():
        from . import gpu
        return gpu.status()

    # ----------------------------------------------------------- storage
    _usage_cache = {"t": 0.0, "bytes": 0}

    def _data_bytes() -> int:
        if time.time() - _usage_cache["t"] > 60:
            total = 0
            for root, _, files in os.walk(store.dir):
                for f in files:
                    try:
                        total += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        pass
            _usage_cache.update(t=time.time(), bytes=total)
        return _usage_cache["bytes"]

    def _require_space(need: int, what: str) -> None:
        free = shutil.disk_usage(store.dir).free
        if free < need:
            raise HTTPException(507, f"Not enough free disk space to {what}: {free / 2**30:.1f} GiB free on the "
                                     f"data drive, about {need / 2**30:.1f} GiB needed.")

    @app.get("/api/storage")
    def storage():
        du = shutil.disk_usage(store.dir)
        return {"data_dir": str(store.dir), "free_bytes": du.free, "total_bytes": du.total,
                "app_data_bytes": _data_bytes()}

    UPLOAD_LIMITS = {"/api/jobs": config.MAX_UPLOAD_BYTES, "/api/track": config.MAX_UPLOAD_BYTES,
                     "/api/flights": MAX_LOG_BYTES + MAX_VIDEO_BYTES}

    @app.middleware("http")
    async def _upload_guard(request: Request, call_next):
        """Reject oversized uploads from the Content-Length header *before* any bytes are spooled, and refuse
        uploads that wouldn't fit on the data drive (with room left for processing)."""
        if request.method == "POST" and request.url.path in UPLOAD_LIMITS:
            try:
                size = int(request.headers.get("content-length", "0"))
            except ValueError:
                size = 0
            limit = UPLOAD_LIMITS[request.url.path] + (1 << 20)     # multipart overhead
            if size > limit:
                return JSONResponse({"detail": f"Upload too large: {size / 2**30:.2f} GiB (limit {limit / 2**30:.1f} GiB)."},
                                    status_code=413)
            free = shutil.disk_usage(store.dir).free
            if size and free < size * 2 + (2 << 30):
                return JSONResponse({"detail": f"Not enough free disk space for this upload: {free / 2**30:.1f} GiB free, "
                                               f"about {(size * 2 + (2 << 30)) / 2**30:.1f} GiB needed (upload + processing)."},
                                    status_code=507)
        return await call_next(request)

    # ----------------------------------------------------------- helpers
    def _check_ext(video: UploadFile) -> str:
        ext = Path(video.filename or "").suffix.lower()
        if ext not in config.ALLOWED_EXTENSIONS:
            raise HTTPException(400, f"Unsupported file type '{ext}'. Allowed: "
                                + ", ".join(sorted(config.ALLOWED_EXTENSIONS)))
        return ext

    def _require_engines(mode: str) -> None:
        miss = tools.missing_for(config.MODES[mode]["needs"])
        if miss:
            raise HTTPException(409, "Missing engines for this mode: " + ", ".join(miss))

    async def _store_upload(job: dict, video: UploadFile, ext: str) -> dict:
        """Stream the upload to disk without blocking the event loop."""
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(video.filename or "video").stem)[:60] or "video"
        src_dir = store.job_dir(job["id"]) / "source"
        src_dir.mkdir()
        dest = src_dir / f"{safe}{ext}"
        size = 0
        try:
            with open(dest, "wb") as f:
                while chunk := await video.read(CHUNK):
                    size += len(chunk)
                    if size > config.MAX_UPLOAD_BYTES:
                        raise HTTPException(413, "Video exceeds 20 GiB limit.")
                    await run_in_threadpool(f.write, chunk)
        except HTTPException:
            store.delete(job["id"])
            raise
        except Exception as e:
            store.delete(job["id"])
            raise HTTPException(500, f"Upload failed: {e}")
        if size == 0:
            store.delete(job["id"])
            raise HTTPException(400, "Empty file.")
        job = store.update(job["id"], source=str(dest), source_bytes=size)
        worker.submit(job["id"])
        return _public(job)

    def _safe_name(video: UploadFile) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(video.filename or "video").stem)[:60] or "video"

    def _public(job: dict) -> dict:
        j = dict(job)
        j.pop("source", None)
        j["queue_position"] = worker.queue_position(job["id"])
        return j

    def _job_or_404(job_id: str) -> dict:
        try:
            return store.get(job_id)
        except KeyError:
            raise HTTPException(404, "Job not found.")

    # ------------------------------------------------------------ jobs
    @app.post("/api/jobs")
    async def create_job(
        video: UploadFile = File(...),
        mode: str = Form("footage"),
        quality: str = Form("draft"),
        name: str = Form(""),
        matcher: str = Form("sequential"),
        camera_model: str = Form("SIMPLE_RADIAL"),
        overlap: int = Form(15),
        blur_threshold: float = Form(config.BLUR_THRESHOLD_DEFAULT),
        dup_threshold: float = Form(config.DUPLICATE_THRESHOLD_DEFAULT),
        max_frames: int = Form(0),
        max_dim: int = Form(0),
        iterations: int = Form(0),
    ):
        if mode not in config.MODES or config.MODES[mode]["group"] != "reconstruction":
            raise HTTPException(400, f"Unknown mode '{mode}'.")
        if quality not in config.PRESETS:
            raise HTTPException(400, f"Unknown quality '{quality}'.")
        if matcher not in config.MATCHERS:
            raise HTTPException(400, "Invalid matcher.")
        if camera_model not in config.CAMERA_MODELS:
            raise HTTPException(400, "Invalid camera model.")
        if not (1 <= overlap <= 100):
            raise HTTPException(400, "overlap must be 1-100.")
        if not (0 <= blur_threshold <= 5000) or not (0 <= dup_threshold <= 50):
            raise HTTPException(400, "Invalid filter thresholds.")
        if max_frames and not (8 <= max_frames <= 5000):
            raise HTTPException(400, "max_frames must be 8-5000.")
        if max_dim and not (256 <= max_dim <= 4096):
            raise HTTPException(400, "max_dim must be 256-4096.")
        if iterations and not (100 <= iterations <= 200_000):
            raise HTTPException(400, "iterations must be 100-200000.")
        ext = _check_ext(video)
        _require_engines(mode)
        params = {"matcher": matcher, "camera_model": camera_model, "overlap": overlap,
                  "blur_threshold": blur_threshold, "dup_threshold": dup_threshold,
                  "max_frames": max_frames or None, "max_dim": max_dim or None,
                  "iterations": iterations or None}
        job = store.create(name=(name.strip()[:80] or _safe_name(video)), mode=mode, quality=quality,
                           params=params, source="")
        return await _store_upload(job, video, ext)

    @app.post("/api/track")
    async def create_track_job(
        video: UploadFile = File(...),
        box_x: float = Form(...), box_y: float = Form(...),
        box_w: float = Form(...), box_h: float = Form(...),
        t0: float = Form(0.0),
        t1: float = Form(0.0),
        size_m: float = Form(0.0),
        hfov_deg: float = Form(82.0),
        horizon_s: float = Form(3.0),
        crop: str = Form("auto"),
        proc_side: int = Form(960),
        render: bool = Form(False),
        name: str = Form(""),
        keyframes: str = Form("[]"),
        pred_model: str = Form("cv"),
    ):
        """Target tracking: follow the object inside the given box (normalised 0-1 full-frame).
        `keyframes` is a JSON list of [t, x, y, w, h] boxes where the user re-marked the target."""
        try:
            kfs = json.loads(keyframes or "[]")
            if not isinstance(kfs, list) or len(kfs) > 200:
                raise ValueError
            kfs = [[float(v) for v in k] for k in kfs]
            for k in kfs:
                if len(k) != 5 or k[0] < 0 or not all(0 <= v <= 1 for v in k[1:3]) \
                        or not (0.002 <= k[3] <= 1 and 0.002 <= k[4] <= 1) or k[1] + k[3] > 1.0001 or k[2] + k[4] > 1.0001:
                    raise ValueError
        except (ValueError, TypeError):
            raise HTTPException(400, "keyframes must be a list of [t, x, y, w, h] boxes inside the frame.")
        if pred_model not in ("cv", "ca"):
            raise HTTPException(400, "pred_model must be 'cv' or 'ca'.")
        if not all(0.0 <= v <= 1.0 for v in (box_x, box_y)) or not (0.002 <= box_w <= 1.0) \
                or not (0.002 <= box_h <= 1.0) or box_x + box_w > 1.0001 or box_y + box_h > 1.0001:
            raise HTTPException(400, "Target box must lie inside the frame (normalised 0-1).")
        if t0 < 0 or t1 < 0 or (t1 and t1 <= t0):
            raise HTTPException(400, "Invalid start/end time.")
        if not (0 <= size_m <= 500):
            raise HTTPException(400, "Target size must be 0-500 m (0 = unknown).")
        if not (20 <= hfov_deg <= 180):
            raise HTTPException(400, "Horizontal FOV must be 20-180 degrees.")
        if not (1 <= horizon_s <= 10):
            raise HTTPException(400, "Prediction horizon must be 1-10 s.")
        if crop not in ("auto", "none"):
            raise HTTPException(400, "crop must be 'auto' or 'none'.")
        if not (320 <= proc_side <= 1920):
            raise HTTPException(400, "proc_side must be 320-1920.")
        ext = _check_ext(video)
        _require_engines("track")
        params = {"track": {"box": [box_x, box_y, box_w, box_h], "t0": t0, "t1": t1 or None,
                            "size_m": size_m, "hfov_deg": hfov_deg, "horizon_s": horizon_s,
                            "crop": crop, "proc_side": proc_side, "render": render,
                            "keyframes": sorted(kfs), "pred_model": pred_model}}
        job = store.create(name=(name.strip()[:80] or _safe_name(video)), mode="track",
                           quality="balanced", params=params, source="")
        return await _store_upload(job, video, ext)

    @app.get("/api/jobs")
    def list_jobs():
        return [_public(j) for j in store.list()]

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = _job_or_404(job_id)
        out = _public(job)
        out["artifacts"] = store.artifacts(job_id)
        return out

    @app.get("/api/jobs/{job_id}/log")
    def get_log(job_id: str, offset: int = 0):
        _job_or_404(job_id)
        text, nxt = store.read_log(job_id, max(0, offset))
        return {"text": text, "offset": nxt}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        job = _job_or_404(job_id)
        if job["status"] in TERMINAL:
            raise HTTPException(409, "Job already finished.")
        worker.cancel(job_id)
        return {"ok": True}

    @app.post("/api/jobs/{job_id}/retry")
    def retry(job_id: str):
        """Re-run a failed / partial / interrupted / cancelled job. Reconstruction jobs resume: stages whose
        inputs are unchanged and whose outputs still exist are reused (see pipeline.Stages)."""
        job = _job_or_404(job_id)
        if job["status"] not in RETRYABLE:
            raise HTTPException(409, f"Only failed, partial, interrupted or cancelled jobs can be retried (this one is {job['status']}).")
        if job["mode"] != "train" and not Path(job.get("source") or "").is_file():
            raise HTTPException(409, "The source video of this project is gone; start a new project instead.")
        job = store.update(job_id, status="queued", stage="Queued (retry)", progress=0.0, error=None,
                           finished=None, resume=True, retries=int(job.get("retries", 0)) + 1)
        store.log(job_id, f"Retry #{job['retries']} requested.")
        worker.submit(job_id)
        return _public(job)

    @app.delete("/api/jobs/{job_id}")
    def delete(job_id: str):
        job = _job_or_404(job_id)
        if job["status"] in ("queued", "running"):
            raise HTTPException(409, "Cancel the job before deleting it.")
        store.delete(job_id)
        return {"ok": True}

    @app.get("/api/jobs/{job_id}/source")
    def get_source(job_id: str):
        """Original upload (HTTP Range supported) - used by the tracking HUD player."""
        job = _job_or_404(job_id)
        p = Path(job.get("source") or "")
        base = (store.job_dir(job_id) / "source").resolve()
        if not p.is_file() or base not in p.resolve().parents:
            raise HTTPException(404, "Source not available.")
        return FileResponse(p, media_type=mimetypes.guess_type(p.name)[0] or "video/mp4")

    @app.get("/api/jobs/{job_id}/files/{path:path}")
    def get_file(request: Request, job_id: str, path: str, download: bool = False):
        _job_or_404(job_id)
        base = store.out_dir(job_id).resolve()
        target = (base / path).resolve()
        if base not in target.parents or not target.is_file():
            raise HTTPException(404, "File not found.")
        mt = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        # Large JSON (scene*.json, track.json) compresses ~3-8x; media/PLY/ZIP are served as-is.
        if (not download and target.suffix == ".json" and target.stat().st_size > GZIP_MIN
                and "gzip" in request.headers.get("accept-encoding", "")):
            gz = _gz_cached(target, store.job_dir(job_id) / ".gzcache" / (target.relative_to(base).as_posix() + ".gz"))
            return FileResponse(gz, media_type=mt, headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
        return FileResponse(target, media_type=mt, filename=target.name if download else None)

    def _gz_cached(src: Path, cache: Path) -> Path:
        """Compress once and reuse (16 MB dense-map previews took ~160 ms of CPU per request).
        The cache is rebuilt whenever the source is newer; it lives outside out/ so it never shows as an export."""
        try:
            if cache.is_file() and cache.stat().st_mtime_ns >= src.stat().st_mtime_ns:
                return cache
        except OSError:
            pass
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(cache.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(gzip.compress(src.read_bytes(), compresslevel=6))
        os.replace(tmp, cache)
        return cache

    # ------------------------------------------------- FPV simulator + flights
    flights = FlightStore(store.dir)
    app.state.flights = flights

    def _flight_or_404(fid: str) -> dict:
        try:
            return flights.get(fid)
        except KeyError:
            raise HTTPException(404, "Flight not found.")

    @app.get("/api/fpv/spec")
    def fpv_spec():
        return fpv_dyn.SPEC

    @app.get("/api/fpv/track")
    def fpv_track(seed: int = 1, gates: int = 6, difficulty: float = 0.6, obstacles: int = 0):
        if not (3 <= gates <= 14) or not (0.0 <= difficulty <= 1.0) or not (0 <= obstacles <= 10):
            raise HTTPException(400, "gates 3-14, difficulty 0-1, obstacles 0-10.")
        return fpv_track_json(seed % (2 ** 31), gates, difficulty, obstacles)

    @app.post("/api/flights")
    async def create_flight(meta: str = Form(...), log: UploadFile = File(...),
                            video: UploadFile | None = File(None)):
        try:
            meta_d = json.loads(meta)
            if not isinstance(meta_d, dict):
                raise ValueError
        except ValueError:
            raise HTTPException(400, "meta must be a JSON object.")
        raw = await log.read(MAX_LOG_BYTES + 1)
        if len(raw) > MAX_LOG_BYTES:
            raise HTTPException(413, "Flight log too large.")
        try:
            log_d = json.loads(raw)
        except ValueError:
            raise HTTPException(400, "Log is not valid JSON.")
        vpath = None
        if video is not None and video.filename:
            vext = Path(video.filename).suffix.lower() or ".webm"
            vpath = flights.dir / f"_upload_{os.getpid()}_{threading.get_ident()}_{time.time_ns()}{vext}"
            size = 0
            try:
                with open(vpath, "wb") as fh:                  # streamed to disk chunk by chunk
                    while chunk := await video.read(CHUNK):
                        size += len(chunk)
                        if size > MAX_VIDEO_BYTES:
                            raise HTTPException(413, "Flight video too large (limit 2 GiB).")
                        await run_in_threadpool(fh.write, chunk)
            except BaseException:
                vpath.unlink(missing_ok=True)
                raise
            if size == 0:
                vpath.unlink(missing_ok=True)
                vpath = None
        try:
            return await run_in_threadpool(flights.create, meta_d, log_d, None, ".webm", vpath)
        except FlightError as e:
            raise HTTPException(400, str(e))
        finally:
            if vpath is not None and vpath.exists():           # create() moves it; leftovers are failures
                vpath.unlink(missing_ok=True)

    @app.get("/api/flights")
    def list_flights():
        return flights.list()

    @app.get("/api/flights/{fid}")
    def get_flight(fid: str):
        return _flight_or_404(fid)

    @app.get("/api/flights/{fid}/log")
    def get_flight_log(request: Request, fid: str):
        _flight_or_404(fid)
        p = flights.flight_dir(fid) / "log.json"
        if "gzip" in request.headers.get("accept-encoding", ""):
            gz = _gz_cached(p, flights.flight_dir(fid) / "log.json.gz")
            return FileResponse(gz, media_type="application/json",
                                headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
        return FileResponse(p, media_type="application/json")

    @app.get("/api/flights/{fid}/video")
    def get_flight_video(fid: str):
        m = _flight_or_404(fid)
        if not m.get("video_file"):
            raise HTTPException(404, "No video recorded for this flight.")
        p = flights.flight_dir(fid) / m["video_file"]
        return FileResponse(p, media_type=mimetypes.guess_type(p.name)[0] or "video/webm")

    @app.get("/api/flights/{fid}/export.csv")
    def get_flight_csv(fid: str):
        m = _flight_or_404(fid)
        data = flights.csv_bytes(fid)
        return Response(data, media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="flight_{m["id"]}.csv"'})

    @app.delete("/api/flights/{fid}")
    def delete_flight(fid: str):
        _flight_or_404(fid)
        flights.delete(fid)
        return {"ok": True}

    # ---------------------------------------------------------- flight features
    def _features(fid: str) -> dict:
        m = _flight_or_404(fid)
        cache = flights.flight_dir(fid) / "features.json"
        if cache.is_file():
            return json.loads(cache.read_text(encoding="utf-8"))
        log = json.loads((flights.flight_dir(fid) / "log.json").read_text(encoding="utf-8"))
        f = flight_features.compute(log["cols"], m)
        cache.write_text(json.dumps(f), encoding="utf-8")
        return f

    @app.get("/api/flights/{fid}/features")
    def get_flight_features(fid: str):
        return _features(fid)

    @app.get("/api/flight-features.csv")
    def all_features_csv():
        import csv as _csv
        import io as _io
        rows = []
        for m in flights.list():
            try:
                rows.append({"id": m["id"], "name": m["name"], "source": m.get("source"),
                             **flight_features.flatten(_features(m["id"]))})
            except Exception:  # noqa: BLE001
                continue
        keys = list(dict.fromkeys(k for r in rows for k in r))
        buf = _io.StringIO()
        w = _csv.DictWriter(buf, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="flight_features.csv"'})

    # ---------------------------------------------------------------- Liftoff
    app.state.liftoff_rec = None

    def _lo_root() -> Path:
        return app.state.liftoff_root if getattr(app.state, "liftoff_root", None) else liftoff.data_dir()

    def _imported() -> dict:
        out = {}
        for m in flights.list():
            rf = (m.get("liftoff") or {}).get("replay_file")
            if rf:
                out[rf] = m["id"]
        return out

    lo_state = store.dir / "liftoff_config_state.json"

    def _port(body, default):
        """Validated UDP port from a JSON body (a bad value is a 400, never a 500)."""
        v = body.get("port", default)
        try:
            port = int(v)
            if isinstance(v, float) and v != port:
                raise ValueError
        except (TypeError, ValueError):
            raise HTTPException(400, "port must be a whole number between 1024 and 65535.")
        if not (1024 <= port <= 65535):
            raise HTTPException(400, "port must be between 1024 and 65535.")
        return port

    def _cfg_port():
        ep = str((liftoff.read_config(_lo_root()) or {}).get("EndPoint", "") or "")
        tail = ep.rsplit(":", 1)[-1]
        return int(tail) if tail.isdigit() else 9001

    @app.get("/api/liftoff/status")
    def liftoff_status():
        root = _lo_root()
        rec = app.state.liftoff_rec
        reps = liftoff.list_replays(root) if root.is_dir() else []
        return {"data_dir": str(root), "found": root.is_dir(), "config": liftoff.read_config(root),
                "config_state": liftoff.config_state(root, lo_state),
                "config_path": str(root / liftoff.CONFIG_NAME), "replays": len(reps),
                "recorder": rec.status() if rec else None, "ffmpeg": bool(tools.find("ffmpeg"))}

    @app.post("/api/liftoff/config")
    def liftoff_install_config(body: dict):
        port = _port(body, 9001)
        try:
            return liftoff.install_config(port, _lo_root(), lo_state)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))

    @app.delete("/api/liftoff/config")
    def liftoff_remove_config(force: bool = False):
        """Removes the app's config and puts back whatever the user had before."""
        return liftoff.remove_config(_lo_root(), lo_state, force=force)

    @app.get("/api/liftoff/replays")
    def liftoff_replays():
        imp = _imported()
        out = []
        for r in liftoff.list_replays(_lo_root()):
            rel = f"{r['folder']}/{r['file']}" if r.get("folder") and r["folder"] != "Recordings" else r["file"]
            out.append({**r, "rel": rel, "imported_flight": imp.get(rel)})
        return out

    @app.post("/api/liftoff/replays/import")
    def liftoff_import(body: dict):
        imp = _imported()
        done, errors = [], []
        files = body.get("files", [])
        if not isinstance(files, list) or not all(isinstance(x, str) for x in files):
            raise HTTPException(400, "files must be a list of replay paths.")
        for rel in files[:500]:
            if rel in imp and not body.get("reimport"):
                continue
            try:
                meta, log = liftoff.replay_to_flight(liftoff.resolve_replay(rel, _lo_root()))
                done.append(flights.create(meta, log)["id"])
            except FileNotFoundError:
                errors.append({"file": rel, "error": "not found in the Liftoff Recordings folder"})
            except (ValueError, FlightError) as e:
                errors.append({"file": rel, "error": str(e)})
        return {"imported": done, "errors": errors}

    @app.post("/api/liftoff/record/start")
    def liftoff_record_start(body: dict):
        if app.state.liftoff_rec and app.state.liftoff_rec.running:
            raise HTTPException(409, "A Liftoff recording is already running.")
        port = _port(body, _cfg_port())
        fields = (liftoff.read_config(_lo_root()) or {}).get("StreamFormat") or liftoff.DEFAULT_FORMAT
        if any(f not in liftoff.STREAM_FIELDS for f in fields):
            raise HTTPException(400, "The telemetry config lists unknown fields.")
        _require_space(2 << 30, "start a Liftoff recording")
        rec = liftoff.TelemetryRecorder(port, fields, spool_dir=store.dir / "flights")
        video = None
        if body.get("capture_video"):
            video = store.dir / "flights" / f"_capture_{int(time.time())}.mp4"
        try:
            rec.start(video, str(body.get("window_title") or "Liftoff")[:80])
        except OSError as e:
            raise HTTPException(409, f"Cannot listen on 127.0.0.1:{port}: {e}")
        app.state.liftoff_rec = rec
        app.state.liftoff_name = str(body.get("name") or "").strip()[:60]
        return rec.status()

    @app.post("/api/liftoff/record/stop")
    def liftoff_record_stop():
        rec = app.state.liftoff_rec
        if not rec or getattr(rec, "finished", False):
            raise HTTPException(409, "No Liftoff recording is running.")
        rec.stop()                                     # also fine if it already stopped itself (disk full)
        rec.finished = True
        st = rec.status()
        try:
            meta, log, raw = rec.to_flight(app.state.liftoff_name or f"Liftoff session {time.strftime('%H:%M:%S')}")
        except ValueError as e:
            if rec.video_path and Path(rec.video_path).exists():
                Path(rec.video_path).unlink(missing_ok=True)
            rec.cleanup()
            return {"saved": False, "reason": str(e), "status": st}
        try:
            f = flights.create(meta, log, video_path=rec.video_path, raw=raw)
        finally:
            rec.cleanup()
        return {"saved": True, "flight": f, "status": st}

    # ------------------------------------------------------------ RL training
    @app.post("/api/train")
    def create_train_job(body: dict):
        if importlib.util.find_spec("torch") is None:
            raise HTTPException(409, "PyTorch is not installed (pip install torch --index-url "
                                     "https://download.pytorch.org/whl/cpu).")

        def num(key, default, lo, hi, cast=float):
            v = body.get(key, default)
            try:
                v = cast(v)
            except (TypeError, ValueError):
                raise HTTPException(400, f"{key} must be a number.")
            if not (lo <= v <= hi):
                raise HTTPException(400, f"{key} must be between {lo} and {hi}.")
            return v

        ids = [str(x) for x in body.get("flights", []) if str(x).isalnum()]
        ids = [i for i in ids if (flights.flight_dir(i) / "log.json").is_file()]
        cfg = {
            "total_steps": num("total_steps", 6_000_000, 100_000, 300_000_000, int),
            "num_envs": num("num_envs", 256, 16, 2048, int),
            "hidden": num("hidden", 128, 32, 512, int),
            "difficulty_start": num("difficulty_start", 0.0, 0.0, 1.0),
            "n_gates": num("n_gates", 6, 3, 12, int),
            "wind_sigma": num("wind_sigma", 0.0, 0.0, 5.0),
            "wind_base": num("wind_base", 0.0, 0.0, 8.0),
            "obstacles": num("obstacles", 0, 0, 8, int),
            "seed": num("seed", 0, 0, 2 ** 31 - 1, int),
            "bc_epochs": num("bc_epochs", 0, 0, 500, int) if ids else 0,
            "lr": num("lr", 3e-4, 1e-5, 1e-2),
            "threads": num("threads", 8, 1, 64, int),
        }
        name = str(body.get("name") or "").strip()[:80] or f"PPO {cfg['total_steps'] // 1_000_000 or '<1'}M steps"
        job = store.create(name=name, mode="train", quality="balanced",
                           params={"train": {"config": cfg, "flights": ids}}, source="")
        worker.submit(job["id"])
        return _public(job)

    @app.get("/api/policies")
    def list_policies():
        out = []
        for j in store.list():
            if j["mode"] == "train" and j["status"] == "done" and (store.out_dir(j["id"]) / "policy.json").is_file():
                s = j.get("summary", {})
                out.append({"id": j["id"], "name": j["name"], "created": j["created"], "eval": s.get("eval"),
                            "env_steps": s.get("env_steps"), "imitation_flights": s.get("imitation_flights", 0)})
        return out

    # ------------------------------------------------------------ static
    # The API has no accounts, so it must only ever be reachable from this PC's own browser:
    #  * Host allow-list  -> a malicious web page can't use DNS rebinding to reach 127.0.0.1:8765
    #  * Origin check     -> another site's page can't POST/DELETE here (CSRF), e.g. delete projects or
    #                        rewrite the Liftoff config
    # SPATIAL3D_ALLOWED_HOSTS adds host names (comma separated) for deliberate LAN use.
    allowed_hosts = {"127.0.0.1", "localhost", "[::1]", "::1", "testserver"} | {
        h.strip().lower() for h in os.environ.get("SPATIAL3D_ALLOWED_HOSTS", "").split(",") if h.strip()}

    @app.middleware("http")
    async def _local_only(request: Request, call_next):
        host = (request.headers.get("host") or "").lower()
        hostname = host[1:].split("]")[0] if host.startswith("[") else host.rsplit(":", 1)[0] if host.count(":") == 1 else host
        if hostname not in allowed_hosts and f"[{hostname}]" not in allowed_hosts:
            return JSONResponse({"detail": "Host not allowed. Spatial3D only answers requests addressed to this PC "
                                           "(127.0.0.1 / localhost); see SPATIAL3D_ALLOWED_HOSTS."}, status_code=421)
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            origin = request.headers.get("origin")
            if origin and origin != "null":
                o_host = origin.split("://", 1)[-1].lower()
                if o_host != host:
                    return JSONResponse({"detail": "Cross-site request refused."}, status_code=403)
        return await call_next(request)

    @app.middleware("http")
    async def _revalidate_static(request: Request, call_next):
        resp = await call_next(request)
        if not request.url.path.startswith("/api"):
            resp.headers["Cache-Control"] = "no-cache"      # always revalidate UI files (cheap 304s)
        return resp

    @app.exception_handler(Exception)
    async def _err(request: Request, exc: Exception):
        """Unexpected errors: full details go to the server log (data/server_errors.log), the browser
        only gets a reference it can quote - never raw exception text."""
        import traceback
        import uuid
        ref = uuid.uuid4().hex[:8]
        line = (f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{ref}] {request.method} {request.url.path}\n"
                + "".join(traceback.format_exception(exc)) + "\n")
        try:
            with open(store.dir / "server_errors.log", "a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:
            pass
        print(line, file=sys.stderr)
        return JSONResponse({"detail": f"Unexpected server error (reference {ref}). Details are in data/server_errors.log."},
                            status_code=500)

    app.mount("/", StaticFiles(directory=config.STATIC_DIR, html=True), name="static")
    return app


_default_app: FastAPI | None = None


def __getattr__(name: str):
    """Lazy `spatial3d.app:app` so importing create_app has no side effects."""
    global _default_app
    if name == "app":
        if _default_app is None:
            _default_app = create_app()
        return _default_app
    raise AttributeError(name)
