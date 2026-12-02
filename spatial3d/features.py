"""Per-flight feature extraction (works for built-in sim flights and imported Liftoff sessions).

All features are computed from the flight log columns (see spatial3d.fpv.dataset.COLS). Values that
depend on the sample rate (accelerations, stick activity) are reported together with the rate, since a
10 Hz Liftoff replay smooths peaks that a 50 Hz log would show.
"""
from __future__ import annotations

import math

import numpy as np

G = 9.81


def _r(x, n=2):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def _segments_ok(t: np.ndarray, p: np.ndarray, jump_mps: float = 80.0) -> np.ndarray:
    """True for steps that are real motion (not a respawn/teleport)."""
    dt = np.maximum(np.diff(t), 1e-4)
    return np.linalg.norm(np.diff(p, axis=0), axis=1) / dt < jump_mps


def compute(cols: dict, meta: dict | None = None) -> dict:
    meta = meta or {}
    c = {k: np.asarray(v, float) for k, v in cols.items()}
    t = c["t"] - c["t"][0]
    n = len(t)
    if n < 5:
        return {"error": "flight too short"}
    dt = np.maximum(np.diff(t), 1e-4)
    rate = 1.0 / float(np.median(dt))
    p = np.stack([c["px"], c["py"], c["pz"]], 1)
    v = np.stack([c["vx"], c["vy"], c["vz"]], 1)
    w = np.stack([c["wx"], c["wy"], c["wz"]], 1)
    q = np.stack([c["qw"], c["qx"], c["qy"], c["qz"]], 1)
    s = np.stack([c["ar"], c["ap"], c["ay"], c["at"]], 1)
    ok = _segments_ok(t, p)
    speed = np.linalg.norm(v, axis=1)
    hspeed = np.linalg.norm(v[:, :2], axis=1)
    airborne = (p[:, 2] > 0.3) | (speed > 1.0)

    # attitude: world z of the body up axis (1 = level, < 0 = inverted)
    up_z = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)
    inverted = up_z < 0
    inversions = int(np.sum(inverted[1:] & ~inverted[:-1]))
    tilt = np.degrees(np.arccos(np.clip(up_z, -1, 1)))

    # accelerations from velocity (exclude respawn steps); "g-load" = |a - g| / g felt along thrust
    a = np.diff(v, axis=0) / dt[:, None]
    a = a[ok]
    gload_all = np.linalg.norm(a + np.array([0, 0, G]), axis=1) / G if len(a) else np.array([np.nan])
    # > 12 g between samples is a collision/landing impact, not flight (racing quads pull roughly 3-8 g)
    impact = gload_all > 12.0
    impacts = int(np.sum(impact[1:] & ~impact[:-1]) + (1 if len(impact) and impact[0] else 0))
    gload = gload_all[~impact] if (~impact).any() else np.array([np.nan])

    wd = np.degrees(np.abs(w))
    rot_roll = float(np.sum(np.abs(w[:-1, 0]) * dt * ok)) / (2 * math.pi)
    rot_pitch = float(np.sum(np.abs(w[:-1, 1]) * dt * ok)) / (2 * math.pi)
    rot_yaw = float(np.sum(np.abs(w[:-1, 2]) * dt * ok)) / (2 * math.pi)

    thr = (s[:, 3] + 1) / 2
    ds = np.abs(np.diff(s, axis=0)) / dt[:, None]
    punch = thr > 0.85
    punch_outs = 0
    run = 0.0
    for i in range(1, n):
        run = run + dt[i - 1] if punch[i] else 0.0
        if punch[i] and run >= 0.3 and not (punch[i - 1] and run - dt[i - 1] >= 0.3):
            punch_outs += 1

    events = meta.get("events") or []
    summ = meta.get("summary") or {}
    path = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)[ok]))
    names = ("roll", "pitch", "yaw")
    feats = {
        "flight": {
            "source": meta.get("source"), "duration_s": _r(t[-1], 1), "sample_rate_hz": _r(rate, 1),
            "airborne_s": _r(float(np.sum(dt * airborne[:-1])), 1),
            "path_m": _r(path, 1), "resets": int(sum(e.get("type") == "reset" for e in events)),
            "crashes": max(int(sum(e.get("type") == "crash" for e in events)), int(bool(summ.get("crashed")))),
            "gates": summ.get("gates"), "liftoff_at_s": next((e["t"] for e in events if e.get("type") == "liftoff"), None),
        },
        "motion": {
            "mean_speed_mps": _r(float(np.mean(speed[airborne])) if airborne.any() else 0.0, 1),
            "p95_speed_mps": _r(float(np.percentile(speed, 95)), 1), "max_speed_mps": _r(float(speed.max()), 1),
            "max_hspeed_mps": _r(float(hspeed.max()), 1),
            "max_climb_mps": _r(float(v[:, 2].max()), 1), "max_descent_mps": _r(float(-v[:, 2].min()), 1),
            "mean_alt_m": _r(float(np.mean(p[airborne, 2])) if airborne.any() else 0.0, 1),
            "max_alt_m": _r(float(p[:, 2].max()), 1),
            "p95_gload": _r(float(np.nanpercentile(gload, 95)), 2), "max_gload": _r(float(np.nanmax(gload)), 2),
            "impacts": impacts, "peak_impact_g": _r(float(gload_all[impact].max()), 1) if impacts else None,
        },
        "attitude": {
            **{f"p95_{k}_rate_dps": _r(float(np.percentile(wd[:, i], 95)), 0) for i, k in enumerate(names)},
            **{f"max_{k}_rate_dps": _r(float(wd[:, i].max()), 0) for i, k in enumerate(names)},
            "rolls_total": _r(rot_roll, 1), "flips_total": _r(rot_pitch, 1), "yaw_turns_total": _r(rot_yaw, 1),
            "inversions": inversions, "inverted_pct": _r(100 * float(np.mean(inverted)), 1),
            "mean_tilt_deg": _r(float(np.mean(tilt[airborne])) if airborne.any() else 0.0, 0),
        },
        "sticks": {
            **{f"mean_abs_{k}": _r(float(np.mean(np.abs(s[:, i]))), 3) for i, k in enumerate(names)},
            **{f"activity_{k}_per_s": _r(float(np.mean(ds[:, i])), 2) for i, k in enumerate(names)},
            **{f"full_deflection_{k}_pct": _r(100 * float(np.mean(np.abs(s[:, i]) > 0.9)), 1) for i, k in enumerate(names)},
            "throttle_mean": _r(float(np.mean(thr)), 3), "throttle_std": _r(float(np.std(thr)), 3),
            "throttle_activity_per_s": _r(float(np.mean(ds[:, 3])), 2),
            "time_above_85pct_throttle_pct": _r(100 * float(np.mean(punch)), 1), "punch_outs": punch_outs,
            "time_zero_throttle_pct": _r(100 * float(np.mean(thr < 0.05)), 1),
        },
    }
    lt = (meta.get("liftoff") or {}).get("lap_times") or []
    if lt:
        feats["laps"] = {"count": len(lt), "best_s": _r(min(lt), 3), "mean_s": _r(float(np.mean(lt)), 3)}
    feats["notes"] = [
        f"Sampled at {rate:.0f} Hz; accelerations, g-load and stick activity are smoothed at low rates "
        "(Liftoff replays are ~10 Hz).",
        "Altitude is relative to the lowest point of the flight (terrain height is not recorded).",
    ]
    return feats


def flatten(f: dict) -> dict:
    out = {}
    for grp, vals in f.items():
        if isinstance(vals, dict):
            for k, v in vals.items():
                out[f"{grp}.{k}"] = v
    return out
