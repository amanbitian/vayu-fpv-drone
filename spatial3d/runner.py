"""Cancellable subprocess runner that streams output into a job log."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Sequence


class Cancelled(Exception):
    """Raised when the user cancels a job."""


class StepFailed(Exception):
    """Raised when an external step fails."""


class CancelToken:
    def __init__(self) -> None:
        self._ev = threading.Event()
        self._procs: set[subprocess.Popen] = set()
        self._lock = threading.Lock()

    def cancel(self) -> None:
        self._ev.set()
        with self._lock:
            procs = list(self._procs)
        for p in procs:
            kill_tree(p)

    @property
    def cancelled(self) -> bool:
        return self._ev.is_set()

    def check(self) -> None:
        if self._ev.is_set():
            raise Cancelled()

    def _add(self, p: subprocess.Popen) -> None:
        with self._lock:
            self._procs.add(p)

    def _remove(self, p: subprocess.Popen) -> None:
        with self._lock:
            self._procs.discard(p)


def kill_tree(p: subprocess.Popen) -> None:
    if p.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)],
                           capture_output=True, check=False)
        else:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            for _ in range(20):
                if p.poll() is not None:
                    return
                time.sleep(0.1)
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass


def default_timeout() -> float:
    """Per-subprocess time limit so a hung engine can't block the single worker forever.
    SPATIAL3D_STAGE_TIMEOUT_H (hours, default 12; 0 disables)."""
    try:
        h = float(os.environ.get("SPATIAL3D_STAGE_TIMEOUT_H", "12"))
    except ValueError:
        h = 12.0
    return h * 3600.0 if h > 0 else 0.0


def run(cmd: Sequence[str], *, log: Callable[[str], None], token: CancelToken,
        cwd: str | Path | None = None, env: dict | None = None,
        ok_codes: Sequence[int] = (0,), name: str | None = None, timeout: float | None = None) -> int:
    """Run a command, stream stdout/stderr to `log`, honour cancellation and a time limit."""
    token.check()
    label = name or Path(cmd[0]).name
    limit = default_timeout() if timeout is None else timeout
    log(f"$ {' '.join(str(c) for c in cmd)}")
    kwargs: dict = {}
    if os.name != "nt":
        kwargs["start_new_session"] = True
    else:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    full_env = {**os.environ, **(env or {})}
    p = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd) if cwd else None, env=full_env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", bufsize=1, **kwargs)
    token._add(p)
    timed_out = threading.Event()

    def _expire() -> None:
        timed_out.set()
        kill_tree(p)

    timer = threading.Timer(limit, _expire) if limit and limit > 0 else None
    if timer:
        timer.daemon = True
        timer.start()
    try:
        assert p.stdout is not None
        for line in p.stdout:
            line = line.rstrip()
            if line:
                log(f"[{label}] {line}")
        p.wait()
    finally:
        if timer:
            timer.cancel()
        token._remove(p)
        if p.poll() is None:
            kill_tree(p)
        if p.stdout:
            p.stdout.close()
    token.check()
    if timed_out.is_set():
        raise StepFailed(f"{label} exceeded the {limit / 3600:.2g} h stage time limit and was stopped "
                         "(SPATIAL3D_STAGE_TIMEOUT_H). Retry resumes from the last finished stage.")
    if p.returncode not in ok_codes:
        raise StepFailed(f"{label} exited with code {p.returncode}")
    return p.returncode
