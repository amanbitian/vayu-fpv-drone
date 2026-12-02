"""Disk-backed job store and single sequential worker."""
from __future__ import annotations

import json
import queue
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

from . import config
from .runner import Cancelled, CancelToken

TERMINAL = {"done", "partial", "failed", "cancelled", "interrupted"}
RETRYABLE = {"partial", "failed", "cancelled", "interrupted"}


def _now() -> float:
    return time.time()


class JobStore:
    def __init__(self, data_dir: Path | None = None) -> None:
        self.dir = Path(data_dir or config.DATA_DIR)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._log_lock = threading.Lock()
        self._cache: dict[Path, tuple[int, dict]] = {}
        self._mark_interrupted()

    # ------------------------------------------------------------ paths
    def job_dir(self, job_id: str) -> Path:
        if not job_id.isalnum():
            raise KeyError(job_id)
        return self.dir / job_id

    def out_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "out"

    # ------------------------------------------------------------- CRUD
    def create(self, *, name: str, mode: str, quality: str, params: dict, source: str) -> dict:
        job_id = uuid.uuid4().hex[:12]
        d = self.job_dir(job_id)
        (d / "out").mkdir(parents=True)
        job = {
            "id": job_id, "name": name, "mode": mode, "quality": quality, "params": params,
            "source": source, "status": "queued", "stage": "Queued", "progress": 0.0,
            "error": None, "created": _now(), "started": None, "finished": None,
            "summary": {},
        }
        self.save(job)
        return job

    def save(self, job: dict) -> None:
        with self._lock:
            d = self.job_dir(job["id"])
            tmp = d / "job.json.tmp"
            tmp.write_text(json.dumps(job, indent=2), encoding="utf-8")
            tmp.replace(d / "job.json")

    def get(self, job_id: str) -> dict:
        try:
            p = self.job_dir(job_id) / "job.json"
        except KeyError:
            raise KeyError(job_id)
        if not p.exists():
            raise KeyError(job_id)
        with self._lock:
            return json.loads(p.read_text(encoding="utf-8"))

    def update(self, job_id: str, **fields) -> dict:
        with self._lock:
            job = self.get(job_id)
            job.update(fields)
            self.save(job)
            return job

    def list(self) -> list[dict]:
        """All jobs, newest first. Parsed job.json files are cached by mtime so frequent UI
        polling only re-reads files that actually changed."""
        jobs, seen = [], set()
        for p in self.dir.glob("*/job.json"):
            try:
                mt = p.stat().st_mtime_ns
                hit = self._cache.get(p)
                if hit is None or hit[0] != mt:
                    hit = (mt, json.loads(p.read_text(encoding="utf-8")))
                    self._cache[p] = hit
                seen.add(p)
                jobs.append(dict(hit[1]))
            except Exception:
                continue
        for gone in set(self._cache) - seen:
            self._cache.pop(gone, None)
        return sorted(jobs, key=lambda j: j["created"], reverse=True)

    def delete(self, job_id: str) -> None:
        d = self.job_dir(job_id)
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    def _mark_interrupted(self) -> None:
        for j in self.list():
            if j["status"] in ("queued", "running"):
                j.update(status="interrupted", stage="Interrupted by restart", finished=_now())
                self.save(j)

    # -------------------------------------------------------------- log
    def log(self, job_id: str, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}\n"
        with self._log_lock:
            with open(self.job_dir(job_id) / "log.txt", "a", encoding="utf-8", newline="\n") as f:
                f.write(line)

    def read_log(self, job_id: str, offset: int = 0, limit: int = 200_000) -> tuple[str, int]:
        p = self.job_dir(job_id) / "log.txt"
        if not p.exists():
            return "", 0
        with open(p, "rb") as f:
            f.seek(offset)
            data = f.read(limit)
        return data.decode("utf-8", errors="replace"), offset + len(data)

    # --------------------------------------------------------- artifacts
    def artifacts(self, job_id: str) -> list[dict]:
        out = self.out_dir(job_id)
        items = []
        if out.exists():
            for p in sorted(out.rglob("*")):
                if p.is_file():
                    rel = p.relative_to(out).as_posix()
                    items.append({"path": rel, "size": p.stat().st_size})
        return items


class Worker:
    """One FIFO worker: reconstruction jobs run strictly one at a time."""

    def __init__(self, store: JobStore, runner) -> None:
        self.store = store
        self.runner = runner  # callable(store, job, token) -> summary dict
        self.q: queue.Queue[str] = queue.Queue()
        self.tokens: dict[str, CancelToken] = {}
        self.current: str | None = None
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name="spatial3d-worker", daemon=True)
        self._thread.start()

    def submit(self, job_id: str) -> None:
        with self._lock:
            self.tokens[job_id] = CancelToken()
        self.q.put(job_id)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            tok = self.tokens.get(job_id)
        if tok is None:
            return False
        tok.cancel()
        job = self.store.get(job_id)
        if job["status"] == "queued":
            self.store.update(job_id, status="cancelled", stage="Cancelled", finished=_now())
        return True

    def shutdown(self) -> None:
        """Server stopping: kill the running job's engine processes and mark it interrupted so it can be
        retried (completed stages are reused). Without this, a restart could orphan COLMAP/Brush."""
        with self._lock:
            cur, tok = self.current, self.tokens.get(self.current) if self.current else None
        if cur and tok:
            self._shutting_down = True
            tok.cancel()
            try:
                self.store.update(cur, status="interrupted", stage="Interrupted by shutdown - Retry to resume",
                                  finished=_now())
                self.store.log(cur, "Server shutting down: job interrupted (Retry resumes from the last finished stage).")
            except KeyError:
                pass

    def queue_position(self, job_id: str) -> int | None:
        with self.q.mutex:
            items = list(self.q.queue)
        return items.index(job_id) + 1 if job_id in items else None

    def _loop(self) -> None:
        while True:
            job_id = self.q.get()
            try:
                self._run_one(job_id)
            except Exception:  # pragma: no cover - last-resort guard
                traceback.print_exc()
            finally:
                with self._lock:
                    self.tokens.pop(job_id, None)
                    self.current = None

    def _run_one(self, job_id: str) -> None:
        try:
            job = self.store.get(job_id)
        except KeyError:
            return
        tok = self.tokens.get(job_id) or CancelToken()
        if tok.cancelled or job["status"] == "cancelled":
            self.store.update(job_id, status="cancelled", stage="Cancelled", finished=_now())
            return
        self.current = job_id
        self.store.update(job_id, status="running", stage="Starting", progress=0.0, started=_now(), error=None)
        try:
            summary = self.runner(self.store, self.store.get(job_id), tok) or {}
            if summary.get("outcome") == "partial":
                missing = [k for k, v in (summary.get("outputs") or {}).items() if v != "ok"]
                self.store.update(job_id, status="partial", stage="Partial: " + ", ".join(missing)[:120],
                                  progress=1.0, finished=_now(), summary=summary,
                                  error="Some requested outputs failed: " + "; ".join(
                                      f"{k}: {v}" for k, v in summary["outputs"].items() if v != "ok")[:600])
                self.store.log(job_id, "Job finished PARTIALLY - see outputs. Use Retry to re-run the failed stages.")
            else:
                self.store.update(job_id, status="done", stage="Complete", progress=1.0,
                                  finished=_now(), summary=summary)
                self.store.log(job_id, "Job complete.")
        except Cancelled:
            if getattr(self, "_shutting_down", False):
                return                                    # shutdown() already marked it interrupted
            self.store.log(job_id, "Job cancelled by user.")
            self.store.update(job_id, status="cancelled", stage="Cancelled", finished=_now())
        except Exception as e:
            self.store.log(job_id, f"FAILED: {e}")
            self.store.log(job_id, traceback.format_exc())
            msg = str(e) or e.__class__.__name__
            self.store.update(job_id, status="failed", stage="Failed", error=msg, finished=_now())
