"""Passive vision-only target tracking and relative-motion analysis for recorded footage.

Pipeline per frame (all in a reduced "working" resolution for speed):

 1. Ego-motion   Sparse Lucas-Kanade flow on *background* corners (target and static overlays
                 masked out) -> RANSAC similarity A(prev->cur). Accumulated into C(cur->ref),
                 so the target is filtered in a camera-motion-free "reference" frame.
 2. Prediction   6-state constant-velocity Kalman filter  [x, y, u, vx, vy, du]
                 with u = ln(apparent size). Position is in reference-frame pixels.
 3. Measurement  Multi-scale normalised template matching around the prediction (adaptive +
                 anchor template). Peak score -> lock confidence. Wide re-acquisition search
                 while the target is lost.
 4. Physics      With a known target size S and camera HFOV (focal length f in px):
                    range      R   = S * f / size_px
                    closing    CLS = -dR/dt = R * du          (positive = approaching)
                    lateral    v   = (v_px / f) * R
                 Time-to-contact  tau = 1 / du  needs neither S nor f.
 5. Prediction   Constant-velocity (or capped constant-acceleration) extrapolation of position and
                 size at +1..+N s, with the propagated Kalman covariance as an uncertainty ellipse.
                 Every run back-tests its own forecasts (causal state at t vs smoothed state at t+tau)
                 against a "stays where it is" baseline, so the predictions carry a measured error.
                 Optional keyframes (user re-marks the target, e.g. after a cut) re-seed the tracker.
 6. Smoothing    Offline Rauch-Tung-Striebel pass for the analysis charts / CSV. The HUD uses the
                 causal (real-time-equivalent) estimates.

This module only *analyses* video. It produces estimates and overlays - no control or guidance
output of any kind. All speeds/ranges are relative to the camera, not absolute.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .runner import CancelToken, StepFailed

LOCKED, DEGRADED, COAST, LOST = 0, 1, 2, 3
STATE_NAMES = ["LOCKED", "DEGRADED", "COAST", "LOST"]


# ====================================================================== parameters
@dataclass
class TrackParams:
    box: tuple[float, float, float, float]       # x, y, w, h normalised to the full frame
    t0: float = 0.0                              # start time (s)
    t1: float | None = None                      # end time (s) or None = end of video
    size_m: float = 0.0                          # characteristic target size in metres (0 = unknown)
    hfov_deg: float = 82.0                       # horizontal FOV of the *visible video area*
    horizon_s: float = 3.0                       # prediction horizon
    crop: str = "auto"                           # "auto" | "none"
    proc_side: int = 960                         # longest side of the working frame
    render: bool = False
    # extra boxes (t, x, y, w, h normalised) where the user re-marked the target, e.g. after a cut
    keyframes: tuple = ()
    pred_model: str = "cv"                       # "cv" constant velocity | "ca" constant acceleration
    # tuning
    sigma_acc_px: float = 160.0                  # target acceleration std (working px/s^2)
    sigma_acc_u: float = 0.08                    # log-size acceleration std (1/s^2)
    lock_score: float = 0.65
    accept_score: float = 0.50
    reacq_score: float = 0.70
    max_coast_s: float = 2.0


# =================================================================== Kalman filter
class CVKalman:
    """Constant-velocity Kalman filter on [x, y, u, vx, vy, du]."""

    def __init__(self, z0, size_px: float, work_w: float, q_xy: float, q_u: float) -> None:
        self.x = np.array([z0[0], z0[1], z0[2], 0.0, 0.0, 0.0])
        self.P = np.diag([(0.3 * size_px) ** 2, (0.3 * size_px) ** 2, 0.15 ** 2,
                          (0.12 * work_w) ** 2, (0.12 * work_w) ** 2, 0.5 ** 2])
        self.q_xy, self.q_u = q_xy, q_u
        self.H = np.hstack([np.eye(3), np.zeros((3, 3))])

    def F(self, dt: float) -> np.ndarray:
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        return F

    def Q(self, dt: float) -> np.ndarray:
        Q = np.zeros((6, 6))
        blk = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        for (i, j), q in (((0, 3), self.q_xy), ((1, 4), self.q_xy), ((2, 5), self.q_u)):
            Q[np.ix_([i, j], [i, j])] = q * blk
        return Q

    def predict(self, dt: float):
        F, Q = self.F(dt), self.Q(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return F

    def update(self, z, r_diag) -> None:
        R = np.diag(r_diag)
        y = np.asarray(z) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        I_KH = np.eye(6) - K @ self.H
        self.x = self.x + K @ y
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form


def rts_smooth(xf, Pf, xp, Pp, Fs):
    """Rauch-Tung-Striebel smoother. Lists indexed by step; Fs[k] maps k-1 -> k (Fs[0] unused)."""
    n = len(xf)
    xs, Ps = [None] * n, [None] * n
    xs[-1], Ps[-1] = xf[-1].copy(), Pf[-1].copy()
    for k in range(n - 2, -1, -1):
        try:
            C = Pf[k] @ Fs[k + 1].T @ np.linalg.inv(Pp[k + 1])
        except np.linalg.LinAlgError:
            C = np.zeros((6, 6))
        xk = xf[k] + C @ (xs[k + 1] - xp[k + 1])
        Pk = Pf[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
        if not (np.all(np.isfinite(xk)) and np.all(np.isfinite(Pk))):
            xk, Pk = xf[k].copy(), Pf[k].copy()      # ill-conditioned step: keep the filtered estimate
        xs[k], Ps[k] = xk, Pk
    return xs, Ps


# ==================================================================== physics
def focal_px(work_w: float, hfov_deg: float) -> float:
    return work_w / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))


def derive(state: np.ndarray, cinv: np.ndarray, f: float, size_m: float, cx: float, cy: float) -> dict:
    """Relative-motion quantities from a filtered state (x,y,u,vx,vy,du) in reference coords."""
    x, y, u, vx, vy, du = state
    p = cinv @ np.array([x, y, 1.0])                 # current-frame pixel position
    vcur = cinv[:2, :2] @ np.array([vx, vy])          # velocity expressed in current camera axes
    out = {"px": float(p[0]), "py": float(p[1]), "size": float(math.exp(u)),
           "az": math.degrees(math.atan2(p[0] - cx, f)),
           "el": math.degrees(math.atan2(cy - p[1], f)),
           "ttc": (1.0 / du) if du > 0.02 else None, "du": float(du)}
    if size_m > 0:
        R = size_m * f / math.exp(u)
        hz = vcur[0] / f * R
        vz = -vcur[1] / f * R                         # up positive (camera axes)
        cls = R * du
        out.update(rng=R, cls=cls, hz=hz, vs=vz, spd=math.sqrt(cls ** 2 + hz ** 2 + vz ** 2))
    return out


def predict_path(state, cinv, f, size_m, cx, cy, taus) -> list[dict]:
    x, y, u, vx, vy, du = state
    pts = []
    for tau in taus:
        s = np.array([x + vx * tau, y + vy * tau, u + du * tau, vx, vy, du])
        d = derive(s, cinv, f, size_m, cx, cy)
        pts.append({"tau": tau, "px": d["px"], "py": d["py"], "size": d["size"], "rng": d.get("rng")})
    return pts


# ============================================================== video access
def probe_layout(path: str | Path, samples: int = 24, side: int = 320, t0: float = 0.0,
                 t1: float | None = None) -> dict:
    """Sample frames, return auto-crop rectangle (normalised) and a static-overlay map.

    Frames are sampled from the analysed segment [t0, t1] when it is at least 1.5 s long: edited
    footage (reels, montages) changes layout and burned-in overlays from shot to shot, so a map built
    over the whole file misses overlays that only exist in the segment being tracked."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise StepFailed("Cannot open video.")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    lo, hi = 0, max(0, n - 2)
    if n > 0 and fps > 0:
        a, b = int(max(0.0, t0) * fps), int((t1 if t1 else n / fps) * fps)
        if b - a >= 1.5 * fps:
            lo, hi = max(0, a), min(n - 2, b)
    idx = np.linspace(lo, hi, samples).astype(int) if n > 0 else [0]
    imgs = []
    sc = side / max(W, H)
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            imgs.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), None, fx=sc, fy=sc,
                                   interpolation=cv2.INTER_AREA).astype(np.float32))
    cap.release()
    crop = (0.0, 0.0, 1.0, 1.0)
    static_map = None
    if len(imgs) >= 6:
        std = np.std(np.stack(imgs), axis=0)
        # Pixels that never change over the whole clip are burned-in overlays / letterbox, not scene.
        static_map = cv2.dilate((std < 4.0).astype(np.uint8), np.ones((5, 5), np.uint8))
        dyn = std > 6.0
        cols = np.where(dyn.mean(axis=0) > 0.25)[0]
        rows = np.where(dyn.mean(axis=1) > 0.25)[0]
        if len(cols) and len(rows):
            x0, x1 = cols.min() / dyn.shape[1], (cols.max() + 1) / dyn.shape[1]
            y0, y1 = rows.min() / dyn.shape[0], (rows.max() + 1) / dyn.shape[0]
            if (x1 - x0) * (y1 - y0) < 0.94 and (x1 - x0) > 0.3 and (y1 - y0) > 0.2:
                crop = (float(x0), float(y0), float(x1 - x0), float(y1 - y0))
    return {"width": W, "height": H, "fps": fps, "frames": n,
            "duration": (n / fps) if fps else 0.0, "crop": crop, "static": static_map}


class FrameSource:
    """Sequential reader yielding (t_seconds, gray_working_frame)."""

    def __init__(self, path, t0: float, t1: float | None, crop, proc_side: int, nominal_fps: float):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise StepFailed("Cannot open video.")
        self.W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)); self.H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.crop = crop
        cx, cy, cw, ch = crop
        self.px = (int(cx * self.W), int(cy * self.H), max(8, int(cw * self.W)), max(8, int(ch * self.H)))
        sc = min(1.0, proc_side / max(self.px[2], self.px[3]))
        self.work = (max(16, int(self.px[2] * sc)) // 2 * 2, max(16, int(self.px[3] * sc)) // 2 * 2)
        self.t1, self.nominal = t1, nominal_fps or 30.0
        self.prev_t: float | None = None
        if t0 > 0:
            self.cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000.0)

    def __iter__(self):
        x, y, w, h = self.px
        while True:
            ok = self.cap.grab()
            if not ok:
                return
            t = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if self.prev_t is not None and not (0.0005 < t - self.prev_t < 0.5):
                t = self.prev_t + 1.0 / self.nominal  # unreliable timestamps -> nominal rate
            if self.t1 is not None and t > self.t1:
                return
            ok, fr = self.cap.retrieve()
            if not ok:
                return
            g = cv2.cvtColor(fr[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, self.work, interpolation=cv2.INTER_AREA)
            self.prev_t = t
            yield t, g

    def close(self) -> None:
        self.cap.release()


# ===================================================================== tracker
class Tracker:
    def __init__(self, g0: np.ndarray, box_w: tuple[float, float, float, float],
                 prm: TrackParams, f: float, bg_mask: np.ndarray | None = None) -> None:
        self.prm, self.f = prm, f
        self.bg_mask = bg_mask           # uint8, 255 = usable background, 0 = static overlay
        self.h, self.w = g0.shape
        # integral image of overlay pixels: target candidates sitting on burned-in UI are rejected
        self.ov_int = None
        if bg_mask is not None:
            self.ov_int = cv2.integral((bg_mask == 0).astype(np.uint8)).astype(np.float64)
        self.anchor = 1.0
        self.anchor_low_for = 0.0
        bx, by, bw, bh = box_w
        bw, bh = max(8.0, bw), max(8.0, bh)
        x0, y0 = int(max(0, min(self.w - bw, bx))), int(max(0, min(self.h - bh, by)))
        x1, y1 = int(min(self.w, x0 + bw)), int(min(self.h, y0 + bh))
        self.T0 = g0[y0:y1, x0:x1].copy()
        self.Tc = self.T0.copy()
        th, tw = self.T0.shape
        self.S0 = math.sqrt(tw * th)
        self.aspect = tw / th
        c0 = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        self.kf = CVKalman((c0[0], c0[1], math.log(self.S0)), self.S0, self.w,
                           prm.sigma_acc_px ** 2, prm.sigma_acc_u ** 2)
        self.C = np.eye(3)               # cur -> ref
        self.prev = g0
        self.t = None
        self.lost_for = 0.0
        self.state = LOCKED
        self.score = 1.0
        self.ego_inl = 0
        self.last_box_cur = (c0[0], c0[1], self.S0)
        self._last_good = self.kf.x.copy()

    # ------------------------------------------------------------ state guard
    def _sanitize(self, dt: float, coasting: bool) -> None:
        """Keep the filter state physically plausible (prevents runaway extrapolation when lost)."""
        x = self.kf.x
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(self.kf.P)):
            x[:] = self._last_good
            self.kf.P = np.diag([(0.3 * self.S0) ** 2] * 2 + [0.15 ** 2] + [(0.06 * self.w) ** 2] * 2 + [0.3 ** 2])
        vmax = 1.0 * max(self.w, self.h)
        x[2] = float(np.clip(x[2], math.log(5.0), math.log(0.9 * min(self.w, self.h))))
        x[3] = float(np.clip(x[3], -vmax, vmax)); x[4] = float(np.clip(x[4], -vmax, vmax))
        x[5] = float(np.clip(x[5], -1.5, 1.5))
        if coasting:  # no evidence of motion any more: let velocities decay instead of extrapolating
            x[3:5] *= math.exp(-dt / 0.6)
            x[5] *= math.exp(-dt / 0.4)
        np.clip(self.kf.P, -1e9, 1e9, out=self.kf.P)

    # ---------------------------------------------------------------- ego-motion
    EGO_MAX_PTS, EGO_MIN_PTS, EGO_REDETECT = 260, 130, 12

    def _ego(self, cur: np.ndarray) -> np.ndarray:
        """Background motion prev -> cur. Corners are detected once and then *carried* frame to frame
        by the optical flow (KLT); they are re-detected only when too few survive or every
        EGO_REDETECT frames. Detection used to run every frame and was ~70 % of tracking time."""
        cx, cy, s = self.last_box_cur
        r = int(min(1.6 * s + 6, max(cur.shape)))
        cx, cy = int(np.clip(cx, -1e4, 1e4)), int(np.clip(cy, -1e4, 1e4))
        pts = getattr(self, "_ego_pts", None)
        if pts is not None and len(pts):                 # never use points that now sit on the target
            p = pts.reshape(-1, 2)
            pts = pts[~((np.abs(p[:, 0] - cx) < r) & (np.abs(p[:, 1] - cy) < r))]
        age = getattr(self, "_ego_age", 0)
        if pts is None or len(pts) < self.EGO_MIN_PTS or age >= self.EGO_REDETECT:
            mask = self.bg_mask.copy() if self.bg_mask is not None else np.full(cur.shape, 255, np.uint8)
            cv2.rectangle(mask, (cx - r, cy - r), (cx + r, cy + r), 0, -1)
            pts = cv2.goodFeaturesToTrack(self.prev, self.EGO_MAX_PTS, 0.01, 8, mask=mask)
            age = 0
        self._ego_pts, self._ego_age = None, age + 1
        if pts is None or len(pts) < 8:
            self.ego_inl = 0
            return np.eye(3)
        pts = np.ascontiguousarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, cur, pts, None, winSize=(21, 21), maxLevel=3)
        st = st.reshape(-1).astype(bool)
        if st.sum() < 8:
            self.ego_inl = 0
            return np.eye(3)
        A, inl = cv2.estimateAffinePartial2D(pts[st], nxt[st], method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if A is None:
            self.ego_inl = 0
            return np.eye(3)
        inl = inl.reshape(-1).astype(bool)
        self.ego_inl = int(inl.sum())
        h, w = cur.shape
        carry = nxt[st][inl].reshape(-1, 2)              # only RANSAC inliers survive (outliers = movers)
        inside = (carry[:, 0] >= 2) & (carry[:, 0] < w - 2) & (carry[:, 1] >= 2) & (carry[:, 1] < h - 2)
        self._ego_pts = carry[inside].reshape(-1, 1, 2)
        return np.vstack([A, [0, 0, 1]])

    # ------------------------------------------------------------------ matching
    SCALE_STEP = 0.04  # ln-scale spacing of the three matching scales

    @staticmethod
    def _parabola(a: float, b: float, c: float) -> float:
        """Vertex offset (-1..1) of a parabola through (-1,a),(0,b),(1,c)."""
        den = a - 2 * b + c
        return 0.0 if abs(den) < 1e-9 else float(np.clip(0.5 * (a - c) / den, -1.0, 1.0))

    def _match(self, gray, pc, s_pred, radius, templates):
        """Multi-scale NCC match with sub-pixel position and sub-scale size refinement.

        Returns (score, centre_xy, size_px, rect) with centre/size measured to sub-pixel/sub-step
        precision (the Kalman filter differentiates size, so staircase quantisation must be avoided).
        """
        per_scale = []
        for k in (-1, 0, 1):
            s = float(np.clip(s_pred * math.exp(k * self.SCALE_STEP), 5.0, 0.9 * min(self.w, self.h)))
            f = s / self.S0
            best = (-1.0, None, None, None, None)
            for tp in templates:
                tw = max(5, int(round(tp.shape[1] * f))); th = max(5, int(round(tp.shape[0] * f)))
                t = cv2.resize(tp, (tw, th), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
                x0 = int(max(0, pc[0] - radius - tw / 2)); y0 = int(max(0, pc[1] - radius - th / 2))
                x1 = int(min(self.w, pc[0] + radius + tw / 2)); y1 = int(min(self.h, pc[1] + radius + th / 2))
                if x1 - x0 <= tw or y1 - y0 <= th:
                    continue
                res = cv2.matchTemplate(gray[y0:y1, x0:x1], t, cv2.TM_CCOEFF_NORMED)
                res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
                if self.ov_int is not None:
                    # fraction of each candidate window covered by static overlay pixels
                    S = self.ov_int
                    rh, rw = res.shape
                    ys, xs = slice(y0, y0 + rh), slice(x0, x0 + rw)
                    ye, xe = slice(y0 + th, y0 + th + rh), slice(x0 + tw, x0 + tw + rw)
                    frac = (S[ye, xe] - S[ys, xe] - S[ye, xs] + S[ys, xs]) / float(tw * th)
                    res[frac > 0.10] = -1.0
                _, mx, _, loc = cv2.minMaxLoc(res)
                if mx > best[0]:
                    ox = oy = 0.0
                    lx, ly = loc
                    if 0 < lx < res.shape[1] - 1:
                        ox = self._parabola(res[ly, lx - 1], res[ly, lx], res[ly, lx + 1])
                    if 0 < ly < res.shape[0] - 1:
                        oy = self._parabola(res[ly - 1, lx], res[ly, lx], res[ly + 1, lx])
                    best = (float(mx), np.array([x0 + lx + ox + tw / 2, y0 + ly + oy + th / 2]),
                            s, (x0 + lx, y0 + ly, tw, th), None)
            per_scale.append(best)
        scores = [b[0] for b in per_scale]
        i = int(np.argmax(scores))
        score, ctr, s, rect, _ = per_scale[i]
        if ctr is None:
            return -1.0, None, None, None
        if i == 1 and per_scale[0][1] is not None and per_scale[2][1] is not None:
            d = self._parabola(scores[0], scores[1], scores[2])      # sub-step size refinement
            s = float(s * math.exp(d * self.SCALE_STEP))
        return score, ctr, s, rect

    # ---------------------------------------------------------------------- step
    def _reseed(self, gray: np.ndarray, box_cur) -> tuple:
        """User keyframe: new templates at the marked box. Returns (centre_cur, size)."""
        bx, by, bw, bh = box_cur
        bw, bh = max(8.0, bw), max(8.0, bh)
        x0, y0 = int(max(0, min(self.w - bw, bx))), int(max(0, min(self.h - bh, by)))
        x1, y1 = int(min(self.w, x0 + bw)), int(min(self.h, y0 + bh))
        self.T0 = gray[y0:y1, x0:x1].copy()
        self.Tc = self.T0.copy()
        th, tw = self.T0.shape
        self.S0 = math.sqrt(tw * th)
        self.aspect = tw / th
        return np.array([(x0 + x1) / 2, (y0 + y1) / 2]), self.S0

    def step(self, gray: np.ndarray, t: float, force_box=None) -> dict:
        prm = self.prm
        dt = 0.0 if self.t is None else max(1e-3, t - self.t)
        A = self._ego(gray)
        self.C = self.C @ np.linalg.inv(A)
        Cinv = np.linalg.inv(self.C)
        F = self.kf.predict(dt)
        self._sanitize(dt, coasting=self.state >= COAST)
        if force_box is not None:
            # Keyframe: a hard measurement from the user. The motion since the last good lock is
            # unknown (e.g. across a cut), so velocity uncertainty is re-inflated as process noise.
            ctr, s = self._reseed(gray, force_box)
            self.kf.P[3:6, 3:6] += np.diag([(0.12 * self.w) ** 2, (0.12 * self.w) ** 2, 0.5 ** 2])
            xp, Pp = self.kf.x.copy(), self.kf.P.copy()
            pr = self.C @ np.array([ctr[0], ctr[1], 1.0])
            self.kf.update((pr[0], pr[1], math.log(s)), [0.5 ** 2, 0.5 ** 2, 0.01 ** 2])
            self.state, self.lost_for, self.score = LOCKED, 0.0, 1.0
            self.anchor, self.anchor_low_for = 1.0, 0.0
            self._sanitize(0.0, coasting=False)
            self._last_good = self.kf.x.copy()
            xf, Pf = self.kf.x.copy(), self.kf.P.copy()
            self.last_box_cur = (float(ctr[0]), float(ctr[1]), s)
            self.prev, self.t = gray, t
            return {"t": t, "F": F, "xp": xp, "Pp": Pp, "xf": xf, "Pf": Pf, "Cinv": Cinv,
                    "score": 1.0, "state": LOCKED, "ego": self.ego_inl, "key": True}
        pc = Cinv @ np.array([self.kf.x[0], self.kf.x[1], 1.0])
        lim_x, lim_y = (-0.25 * self.w, 1.25 * self.w), (-0.25 * self.h, 1.25 * self.h)
        if not (lim_x[0] <= pc[0] <= lim_x[1] and lim_y[0] <= pc[1] <= lim_y[1]):
            pc = np.array([np.clip(pc[0], *lim_x), np.clip(pc[1], *lim_y)])
            self.kf.x[:2] = (self.C @ np.array([pc[0], pc[1], 1.0]))[:2]
            self.kf.x[3:5] = 0.0
        xp, Pp = self.kf.x.copy(), self.kf.P.copy()
        x, y, u = self.kf.x[:3]
        s_pred = math.exp(u)
        sig = math.sqrt(max(Pp[0, 0], 1.0))
        speed = math.hypot(self.kf.x[3], self.kf.x[4])
        radius = 2.5 * sig + speed * dt * 1.5 + 0.75 * s_pred
        lost = self.state >= COAST
        if lost:
            radius *= 1.0 + 0.5 * (self.lost_for / max(dt, 1e-3)) ** 0.5
        radius = float(np.clip(radius, 14.0, max(self.w, self.h)))
        templates = [self.Tc, self.T0] if lost else [self.Tc]
        score, ctr, s_meas, rect = self._match(gray, pc, s_pred, radius, templates)

        near = ctr is not None and float(np.hypot(*(ctr - pc[:2]))) < max(1.2 * s_pred, 3.0 * sig)
        need = prm.reacq_score if (lost and not near) else prm.accept_score
        accepted = ctr is not None and score >= need
        if accepted:
            pr = self.C @ np.array([ctr[0], ctr[1], 1.0])
            z = (pr[0], pr[1], math.log(s_meas))
            q = float(np.clip((score - 0.3) / 0.6, 0.05, 1.0))
            sx = max(0.7, 0.06 * s_meas) / q
            self.kf.update(z, [sx ** 2, sx ** 2, (0.03 / q) ** 2])
            self.lost_for = 0.0
            # Identity check: does the matched patch still resemble the target the user boxed? The
            # adaptive template can drift onto something else while scoring high against itself.
            if rect is not None:
                px_, py_, tw_, th_ = rect
                patch0 = gray[py_:py_ + th_, px_:px_ + tw_]
                if patch0.size and patch0.shape == (th_, tw_):
                    p0 = cv2.resize(patch0, (self.T0.shape[1], self.T0.shape[0]), interpolation=cv2.INTER_AREA)
                    a = float(cv2.matchTemplate(p0, self.T0, cv2.TM_CCOEFF_NORMED)[0, 0])
                    self.anchor = 0.8 * self.anchor + 0.2 * (a if np.isfinite(a) else 0.0)
            self.anchor_low_for = self.anchor_low_for + dt if self.anchor < 0.25 else 0.0
            drifted = self.anchor_low_for > 0.5
            self.state = LOCKED if (score >= prm.lock_score and not drifted) else DEGRADED
            if score > 0.78 and rect is not None and not drifted:
                px, py, tw, th = rect
                patch = gray[py:py + th, px:px + tw]
                if patch.shape == (th, tw):
                    patch = cv2.resize(patch, (self.Tc.shape[1], self.Tc.shape[0]), interpolation=cv2.INTER_AREA)
                    self.Tc = cv2.addWeighted(self.Tc, 0.92, patch, 0.08, 0)
        else:
            self.lost_for += dt
            self.state = COAST if self.lost_for <= prm.max_coast_s else LOST
        self._sanitize(0.0, coasting=False)
        if self.state <= DEGRADED:
            self._last_good = self.kf.x.copy()
        xf, Pf = self.kf.x.copy(), self.kf.P.copy()
        self.score = max(0.0, score)
        p_cur = Cinv @ np.array([xf[0], xf[1], 1.0])
        self.last_box_cur = (float(p_cur[0]), float(p_cur[1]), math.exp(xf[2]))
        self.prev, self.t = gray, t
        return {"t": t, "F": F, "xp": xp, "Pp": Pp, "xf": xf, "Pf": Pf, "Cinv": Cinv,
                "score": self.score, "state": self.state, "ego": self.ego_inl, "anchor": self.anchor}


# ================================================================ prediction
def accel_estimates(steps: list[dict], window_s: float = 0.4) -> list[np.ndarray]:
    """Causal acceleration (reference px/s^2) from filtered velocities over the last `window_s`."""
    out, ts = [], [s["t"] for s in steps]
    j = 0
    for k, s in enumerate(steps):
        while ts[k] - ts[j] > window_s:
            j += 1
        dt = ts[k] - ts[j]
        if dt < 0.1 or s.get("key") or any(steps[i].get("key") for i in range(j + 1, k + 1)):
            out.append(np.zeros(2))
        else:
            out.append((s["xf"][3:5] - steps[j]["xf"][3:5]) / dt)
    return out


def predict_state(x: np.ndarray, a: np.ndarray, tau: float, model: str) -> np.ndarray:
    """Extrapolate [x,y,u,vx,vy,du] by tau with model cv | ca | static."""
    s = x.copy()
    if model == "static":
        s[3:6] = 0.0
        return s
    s[0:3] = x[0:3] + x[3:6] * tau
    if model == "ca":
        # constant acceleration, capped so a noisy estimate can't fling the prediction off-screen
        acc = a.copy()
        lim = 1.5 * max(np.hypot(x[3], x[4]), 20.0) / max(tau, 1e-3)
        n = float(np.hypot(*acc))
        if n > lim:
            acc *= lim / n
        s[0:2] += 0.5 * acc * tau ** 2
        s[3:5] = x[3:5] + acc * tau
    return s


def pred_cov(kf_like: "CVKalman", P: np.ndarray, tau: float) -> np.ndarray:
    F, Q = kf_like.F(tau), kf_like.Q(tau)
    return F @ P @ F.T + Q


def backtest(steps: list[dict], xs: list[np.ndarray], taus: list[float], kf_like: "CVKalman",
             accels: list[np.ndarray]) -> dict:
    """How good were the predictions? For every locked frame k, extrapolate the *causal* state by tau
    and compare with the best (smoothed) estimate at k+tau, also locked. Errors are measured in the
    camera-motion-compensated reference frame, in working pixels and in multiples of the target size."""
    ts = np.array([s["t"] for s in steps])
    ok = np.array([s["state"] <= DEGRADED for s in steps])
    models = ("cv", "ca", "static")
    res = {"taus": taus, "models": {}, "coverage95_cv": [], "n": [],
           "kind": "consistency check: forecasts compared with this tracker's own smoothed track, "
                   "not with independent ground truth"}
    errs = {m: [[] for _ in taus] for m in models}
    rel = {m: [[] for _ in taus] for m in models}
    inside = [[] for _ in taus]
    fps = 1.0 / max(np.median(np.diff(ts)), 1e-3) if len(ts) > 2 else 30.0
    for k in range(len(steps)):
        if not ok[k] or steps[k].get("key"):
            continue
        xk = steps[k]["xf"]
        size = math.exp(xk[2])
        for i, tau in enumerate(taus):
            j = int(np.searchsorted(ts, ts[k] + tau))
            if j >= len(ts) or abs(ts[j] - ts[k] - tau) > 1.0 / fps or not ok[j]:
                continue
            if any(steps[q].get("key") for q in range(k + 1, j + 1)):
                continue                                    # user re-marked in between: not a forecast
            truth = xs[j][:2]
            for m in models:
                e = float(np.hypot(*(predict_state(xk, accels[k], tau, m)[:2] - truth)))
                errs[m][i].append(e); rel[m][i].append(e / size)
            Pt = pred_cov(kf_like, steps[k]["Pf"], tau)[:2, :2]
            d = predict_state(xk, accels[k], tau, "cv")[:2] - truth
            try:
                inside[i].append(float(d @ np.linalg.solve(Pt, d)))
            except np.linalg.LinAlgError:
                pass
    for m in models:
        res["models"][m] = {
            "median_px": [_r(np.median(e), 1) if e else None for e in errs[m]],
            "p90_px": [_r(np.percentile(e, 90), 1) if e else None for e in errs[m]],
            "median_target_sizes": [_r(np.median(r), 2) if r else None for r in rel[m]],
        }
    # Raw filter covariance is only as honest as the tuned process noise. Report how often the truth
    # fell inside the raw 95 % ellipse, and the factor that makes it hold on this clip (the HUD draws
    # the calibrated ellipse; with < 20 samples the raw one is kept).
    res["coverage95_cv"] = [_r(100 * np.mean(np.array(v) <= 5.991), 1) if v else None for v in inside]
    res["cov_scale"] = [_r(float(np.clip(np.percentile(v, 95) / 5.991, 0.02, 50.0)), 4) if len(v) >= 20 else 1.0
                        for v in inside]
    res["n"] = [len(e) for e in errs["cv"]]
    res["coverage_pct"] = [_r(100 * n_ / max(1, len(steps)), 1) for n_ in res["n"]]   # share of frames scored
    med = {m: res["models"][m]["median_px"][0] for m in models}
    valid = {m: v for m, v in med.items() if v is not None}
    res["best_at_1s"] = min(valid, key=valid.get) if valid else None
    return res


# ===================================================================== driver
def _r(v, n=4):
    return None if v is None else round(float(v), n)


def run(video: str | Path, prm: TrackParams, out_dir: Path, *, log: Callable[[str], None],
        token: CancelToken, progress: Callable[[float, str], None]) -> dict:
    """Track the selected target through the video and write track.json / track.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    layout = probe_layout(video, t0=prm.t0, t1=prm.t1)
    W, H, fps = layout["width"], layout["height"], layout["fps"]
    bx, by, bw, bh = prm.box
    crop = (0.0, 0.0, 1.0, 1.0)
    if prm.crop == "auto":
        c = layout["crop"]
        if c[0] <= bx and c[1] <= by and bx + bw <= c[0] + c[2] and by + bh <= c[1] + c[3]:
            crop = c
        elif c != (0.0, 0.0, 1.0, 1.0):
            log("Auto-crop ignored: the selected target lies outside the detected video area.")
    log(f"Video {W}x{H} @ {fps:.2f} fps; analysis crop = {tuple(round(v, 3) for v in crop)}")

    src = FrameSource(video, prm.t0, prm.t1, crop, prm.proc_side, fps)
    ww, wh = src.work
    cx0, cy0, cw, ch = crop
    sx, sy = ww / cw, wh / ch                       # normalised full-frame -> working px
    box_w = ((bx - cx0) * sx, (by - cy0) * sy, bw * sx, bh * sy)
    f = focal_px(ww, prm.hfov_deg)
    ccx, ccy = ww / 2, wh / 2
    log(f"Working resolution {ww}x{wh}; f = {f:.1f} px (HFOV {prm.hfov_deg} deg); target size = "
        f"{prm.size_m or 'unknown'} m")

    bg_mask = None
    sm = layout.get("static")
    if sm is not None:
        sh, sw = sm.shape
        reg = sm[int(cy0 * sh):max(int(cy0 * sh) + 1, int((cy0 + ch) * sh)),
                 int(cx0 * sw):max(int(cx0 * sw) + 1, int((cx0 + cw) * sw))]
        bg = (1 - cv2.resize(reg, (ww, wh), interpolation=cv2.INTER_NEAREST)).astype(np.uint8) * 255
        frac = float(np.mean(bg > 0))
        if frac < 0.12:
            log(f"Static-overlay mask would remove {100 * (1 - frac):.0f}% of the frame; ignoring it (static camera?).")
        else:
            bg_mask = bg
            log(f"Static-overlay mask: {100 * (1 - frac):.1f}% of the analysis area excluded from ego-motion.")

    keys = []
    for kf_ in sorted(prm.keyframes or (), key=lambda k: k[0]):
        kt, kx, ky, kw, kh = kf_
        if kt <= prm.t0 + 1e-3:
            continue
        keys.append((kt, ((kx - cx0) * sx, (ky - cy0) * sy, kw * sx, kh * sy)))
    if keys:
        log(f"{len(keys)} keyframe(s): target re-marked at " + ", ".join(f"{k[0]:.2f}s" for k in keys))

    steps: list[dict] = []
    trk: Tracker | None = None
    total_frames = layout["frames"] or 0
    n_read = 0
    half_frame = 0.5 / (fps or 30.0)
    try:
        for t, g in src:
            if trk is None:
                trk = Tracker(g, box_w, prm, f, bg_mask)
                trk.t = t
                steps.append({"t": t, "F": np.eye(6), "xp": trk.kf.x.copy(), "Pp": trk.kf.P.copy(),
                              "xf": trk.kf.x.copy(), "Pf": trk.kf.P.copy(), "Cinv": np.eye(3),
                              "score": 1.0, "state": LOCKED, "ego": 0})
            else:
                force = None
                if keys and t >= keys[0][0] - half_frame:
                    force = keys.pop(0)[1]
                steps.append(trk.step(g, t, force_box=force))
            n_read += 1
            if n_read % 20 == 0:
                token.check()
                if total_frames:
                    progress(min(1.0, n_read / max(1, total_frames - int(prm.t0 * fps))) * 0.9, "Tracking target")
    finally:
        src.close()
    if len(steps) < 5 or trk is None:
        raise StepFailed("Too few frames to track (check the start time).")
    log(f"Tracked {len(steps)} frames")

    # ---- offline smoothing (RTS)
    progress(0.92, "Smoothing trajectory")
    xs, _ = rts_smooth([s["xf"] for s in steps], [s["Pf"] for s in steps],
                       [s["xp"] for s in steps], [s["Pp"] for s in steps], [s["F"] for s in steps])

    taus = [float(i) for i in range(1, int(max(1, round(prm.horizon_s))) + 1)]
    cols = {k: [] for k in ("t", "x", "y", "w", "h", "conf", "state", "ego", "key",
                            "rng", "spd", "vs", "hz", "cls", "ttc", "az", "el",
                            "x_s", "y_s", "rng_s", "spd_s", "vs_s", "cls_s", "ttc_s",
                            "rx_s", "ry_s", "rz_s")}
    pred = [{"x": [], "y": [], "rng": [], "size": [], "cov": [], "rx": [], "rz": []} for _ in taus]
    sa = math.sqrt(trk.aspect)
    accels = accel_estimates(steps)
    model = prm.pred_model if prm.pred_model in ("cv", "ca") else "cv"
    D = np.diag([cw / ww, ch / wh])                   # working px -> normalised full-frame

    def nx(px): return cx0 + px / ww * cw
    def ny(py): return cy0 + py / wh * ch

    def rel3d(d):
        """Camera-relative position (m): x right, y up, z forward. Needs range."""
        if d.get("rng") is None:
            return None, None, None
        az, el, R = math.radians(d["az"]), math.radians(d["el"]), d["rng"]
        return R * math.cos(el) * math.sin(az), R * math.sin(el), R * math.cos(el) * math.cos(az)

    for k, (st, xsm) in enumerate(zip(steps, xs)):
        d = derive(st["xf"], st["Cinv"], f, prm.size_m, ccx, ccy)
        ds = derive(xsm, st["Cinv"], f, prm.size_m, ccx, ccy)
        cols["t"].append(_r(st["t"], 3))
        cols["x"].append(_r(nx(d["px"]))); cols["y"].append(_r(ny(d["py"])))
        cols["w"].append(_r(d["size"] * sa / ww * cw)); cols["h"].append(_r(d["size"] / sa / wh * ch))
        cols["conf"].append(_r(min(1.0, max(0.0, (st["score"] - 0.25) / 0.65)), 3))
        cols["state"].append(st["state"]); cols["ego"].append(st["ego"]); cols["key"].append(1 if st.get("key") else 0)
        for c in ("rng", "spd", "vs", "hz", "cls", "ttc", "az", "el"):
            cols[c].append(_r(d.get(c), 3))
        cols["x_s"].append(_r(nx(ds["px"]))); cols["y_s"].append(_r(ny(ds["py"])))
        for c in ("rng", "spd", "vs", "cls", "ttc"):
            cols[c + "_s"].append(_r(ds.get(c), 3))
        for c, v in zip(("rx_s", "ry_s", "rz_s"), rel3d(ds)):
            cols[c].append(_r(v, 2))
        L = st["Cinv"][:2, :2]
        for i, tau in enumerate(taus):
            ps = predict_state(st["xf"], accels[k], tau, model)
            dp = derive(ps, st["Cinv"], f, prm.size_m, ccx, ccy)
            pred[i]["x"].append(_r(nx(dp["px"]))); pred[i]["y"].append(_r(ny(dp["py"])))
            pred[i]["rng"].append(_r(dp.get("rng"), 2)); pred[i]["size"].append(_r(dp["size"] / ww * cw))
            S = D @ L @ pred_cov(trk.kf, st["Pf"], tau)[:2, :2] @ L.T @ D   # 1-sigma, normalised
            pred[i]["cov"].append([_r(S[0, 0], 7), _r(S[0, 1], 7), _r(S[1, 1], 7)])
            rx, _, rz = rel3d(dp)
            pred[i]["rx"].append(_r(rx, 2)); pred[i]["rz"].append(_r(rz, 2))

    states = np.array(cols["state"])
    # Headline numbers only from frames where the target was actually measured (LOCKED / DEGRADED);
    # coasting/lost frames are extrapolations and must not set "min range" or "peak closing rate".
    held = states <= DEGRADED
    pick = lambda key, ok=lambda v: True: np.array([v for v, h in zip(cols[key], held) if h and v is not None and ok(v)])
    rng = pick("rng_s") if prm.size_m > 0 else np.array([])
    cls_ = pick("cls_s") if prm.size_m > 0 else np.array([])
    ttc = pick("ttc_s", lambda v: 0 < v < 120)
    # a "lost event" = a coasting/lost spell lasting >= 0.2 s (single-frame flickers are not events)
    tarr = np.array(cols["t"], float)
    lost_events, start = 0, None
    for i_, st_ in enumerate(states):
        if st_ >= COAST and start is None:
            start = tarr[i_]
        elif st_ < COAST and start is not None:
            lost_events += int(tarr[i_] - start >= 0.2)
            start = None
    if start is not None:
        lost_events += int(tarr[-1] - start >= 0.2)
    summary = {
        "frames": len(steps), "duration_s": _r(steps[-1]["t"] - steps[0]["t"], 2),
        "locked_pct": _r(100 * np.mean(states == LOCKED), 1),
        "degraded_pct": _r(100 * np.mean(states == DEGRADED), 1),
        "coast_lost_pct": _r(100 * np.mean(states >= COAST), 1),
        "lost_events": lost_events,
        "headline_frames_pct": _r(100 * float(np.mean(held)), 1),
        "mean_confidence": _r(np.mean(cols["conf"]), 3),
        "ego_inliers_median": int(np.median(cols["ego"])),
        "min_range_m": _r(rng.min(), 1) if len(rng) else None,
        "max_range_m": _r(rng.max(), 1) if len(rng) else None,
        "peak_closing_mps": _r(cls_.max(), 1) if len(cls_) else None,
        "min_ttc_s": _r(ttc.min(), 2) if len(ttc) else None,
    }
    bt = backtest(steps, xs, taus, trk.kf, accels)
    for i, sc in enumerate(bt["cov_scale"]):                    # calibrated uncertainty for the HUD
        pred[i]["cov"] = [None if c is None else [_r(v * sc, 7) for v in c] for c in pred[i]["cov"]]
    summary["prediction"] = bt
    summary["pred_model"] = model
    summary["keyframes_used"] = int(sum(cols["key"]))
    lk, dg = summary["locked_pct"], summary["degraded_pct"]
    if lk >= 70 and lost_events <= 2:
        summary["quality"], summary["quality_note"] = "good", "Target held with high confidence for most of the clip."
    elif lk + dg >= 40:
        summary["quality"], summary["quality_note"] = "partial", (
            "Lock was intermittent or low-confidence. Treat range/speed numbers as indicative only; "
            "check the HUD to see where it followed the target.")
    else:
        summary["quality"], summary["quality_note"] = "poor", (
            "The target was mostly lost. Typical causes: tiny/blurred target, hard cuts or zooms in the "
            "video, burned-in overlays, or a box that is not tight on the target. Use original footage.")
    # Motion-consistency check. A real moving target is better predicted by its velocity than by
    # "it stays where it is". If not, the track is probably jittering on the wrong thing (overlay,
    # background) even if the matcher scores are high - don't call that "good".
    cvm, stm = bt["models"]["cv"]["median_px"][0], bt["models"]["static"]["median_px"][0]
    summary["motion_consistent"] = None
    if bt["n"][0] >= 30 and cvm is not None and stm is not None:
        summary["motion_consistent"] = bool(cvm <= 1.2 * stm or stm < 0.5 * math.exp(steps[0]["xf"][2]))
        if not summary["motion_consistent"]:
            if summary["quality"] == "good":
                summary["quality"] = "partial"
            summary["quality_note"] += (" Warning: the target's measured motion predicts worse than assuming it"
                                        " stands still, which usually means the track jumped to something else"
                                        " (a burned-in overlay or background). Check the HUD and add keyframes.")
    track = {
        "version": 1,
        "meta": {"video_w": W, "video_h": H, "fps": fps, "crop": [round(v, 4) for v in crop],
                 "work": [ww, wh], "f_px": round(f, 2), "hfov_deg": prm.hfov_deg,
                 "size_m": prm.size_m, "t0": prm.t0, "taus": taus,
                 "aspect": round(trk.aspect, 3), "states": STATE_NAMES,
                 "note": "Camera-relative estimates from monocular vision; not absolute or GPS-referenced."},
        "summary": summary, "cols": cols, "pred": pred,
    }
    (out_dir / "track.json").write_text(json.dumps(track, separators=(",", ":")), encoding="utf-8")
    with open(out_dir / "track.csv", "w", encoding="utf-8", newline="\n") as fh:
        keys = ["t", "x_s", "y_s", "conf", "state", "rng_s", "spd_s", "vs_s", "cls_s", "ttc_s"]
        fh.write(",".join(keys) + "\n")
        for i in range(len(steps)):
            fh.write(",".join("" if cols[k][i] is None else str(cols[k][i]) for k in keys) + "\n")
    return summary
