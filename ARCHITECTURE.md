# Spatial3D — Architecture

Local-first video analysis studio: **3D reconstruction** from drone/handheld footage, **vision-only target tracking**, and (v0.3) a **browser FPV simulator with flight logging** plus **reinforcement-learning training of a drone-flying policy**. Browser UI + FastAPI backend + one sequential worker. No cloud calls, accounts or telemetry.

| | |
|---|---|
| Version | 0.4 (v0.3 + gap audit: OpenMVS on Windows, prediction back-test, keyframes, Liftoff integration, flight features; see §11) |
| Runtime | Python 3.11–3.14, OpenCV, NumPy, FastAPI/Uvicorn (+ optional PyTorch CPU for RL); vanilla HTML/CSS/JS front end (no build step, no CDN) |
| External engines | FFmpeg/FFprobe (optional), COLMAP, Brush, OpenMVS (optional per mode) |
| Platforms | Windows 11 (verified) and Ubuntu 24.04 (scripts provided, not run in this environment) |

---

## 1. System overview

```mermaid
flowchart TB
  subgraph Browser["Browser (static files, no framework)"]
    UI1["New reconstruction<br/>app.js"]
    UI2["Target tracking<br/>track.js: picker + HUD player + charts"]
    UI3["Project library / Engines<br/>app.js"]
    VW["Sparse cloud viewer<br/>viewer.js (software rasteriser)"]
  end

  subgraph API["FastAPI app (spatial3d/app.py) — loopback only"]
    R1["/api/jobs  (reconstruction)"]
    R2["/api/track (tracking)"]
    R3["/api/jobs/{id}/…  log · cancel · delete · files · source"]
    R4["/api/config  engine detection"]
  end

  subgraph Core["Job engine (jobs.py)"]
    ST["JobStore<br/>data/&lt;id&gt;/job.json + log.txt"]
    WK["Worker<br/>single FIFO thread · cancel tokens"]
  end

  subgraph Pipes["pipeline.py"]
    P0["preprocess: probe → extract → filter → overlap hint"]
    P1["COLMAP sparse → export"]
    P2["undistort → Brush → gaussian.ply"]
    P3["undistort → OpenMVS → dense/mesh/texture"]
    P4["run_tracking"]
  end

  subgraph Tracking["tracking.py / tracking_render.py"]
    T1["layout probe · static mask"]
    T2["ego-motion (LK + RANSAC)"]
    T3["template matcher (multi-scale NCC)"]
    T4["Kalman + RTS smoother"]
    T5["physics: range · closing · TTC · prediction"]
  end

  Engines["External binaries<br/>ffmpeg · colmap · brush · OpenMVS"]
  Disk[("data/&lt;job id&gt;/<br/>source · frames · colmap · out")]

  UI1 & UI2 & UI3 --> API
  VW -.reads scene.json.-> API
  UI2 -.reads track.json, source video.-> API
  R1 & R2 --> ST --> WK --> Pipes
  P0 -->|FFmpeg or OpenCV| Engines
  P1 & P2 & P3 --> Engines
  P4 --> Tracking
  Pipes --> Disk
  API --> Disk
```

**Design rules**

1. **One job at a time.** Reconstruction and tracking share a single worker to avoid RAM/GPU contention. Queue position is shown in the UI.
2. **Everything is a file.** Job state, logs and results live under `data/<id>/`; the app can be restarted at any time (running jobs become `interrupted`).
3. **Graceful engine degradation.** Every mode declares the engines it needs; the UI greys out modes whose engines are missing and the API refuses them with `409`. FFmpeg is optional (OpenCV fallback).
4. **Compute in the worker, draw in the browser.** The tracker writes numbers (`track.json`); the HUD is drawn live on a canvas over the original video, so the overlay is interactive and costs no re-encode. A burned-in MP4 is optional.

---

## 2. Repository layout

```
Drishti3D/
├─ spatial3d/
│  ├─ app.py            FastAPI routes, validation, upload streaming, JSON gzip, Range-served source
│  ├─ config.py         presets, modes (group: reconstruction | tracking), limits
│  ├─ tools.py          engine discovery: env var → PATH → <project>/tools/** (cached)
│  ├─ jobs.py           JobStore (mtime-cached listing, atomic writes) + sequential Worker
│  ├─ runner.py         cancellable subprocess runner (process-tree kill), CancelToken
│  ├─ pipeline.py       mode orchestration, progress spans, run_tracking()
│  ├─ video.py          ffprobe/OpenCV probe, extraction, parallel blur/duplicate filter, overlap hint
│  ├─ engines.py        COLMAP / Brush / OpenMVS wrappers with runtime CLI-flag detection
│  ├─ geometry.py       COLMAP text parsing, camera centres, PLY I/O, scene.json
│  ├─ tracking.py       target tracker + relative-motion analysis  (§5)
│  ├─ tracking_render.py server-side HUD → annotated MP4 (FFmpeg pipe, mp4v fallback)
│  └─ static/           index.html · style.css · app.js · viewer.js · track.js
├─ spatial3d/fpv/       quadrotor dynamics, gate courses, vectorised RL env, PPO, policy export (§10)
├─ spatial3d/flights.py recorded-flight store (video + sticks + state + environment)
├─ spatial3d/liftoff.py Liftoff replay decoder, UDP telemetry recorder, frame conversion (§11)
├─ spatial3d/features.py per-flight feature extraction (§11)
├─ tests/               59 tests (27 + 19 FPV/RL + 13 gap-audit) + synthetic generators with exact ground truth (synth.py, synth_track.py)
├─ scripts/             e2e.py · tour_test.py · cancel_test.py · synth_track_job.py · reel_job.py
├─ tools/               project-local FFmpeg / COLMAP / Brush (not part of the source)
├─ data/                job folders (created at run time)
├─ start.sh · start.ps1 · requirements.txt
└─ README.md · ARCHITECTURE.md · TEST_RESULTS.md · SETUP_LOG.md
```

---

## 3. Components

### 3.1 Front end (`spatial3d/static/`)
| File | Responsibility |
|---|---|
| `app.js` | Tabs, mode cards, quality presets, upload with progress (XHR), project library, job polling (1.5 s while active, 5 s idle), footage report, engine table |
| `viewer.js` | Dependency-free sparse-cloud viewer: z-buffered `ImageData` rasteriser, orbit/pan/zoom, XY/XZ/YZ orthographic views, camera path + frusta. Level-of-detail while dragging (≤40 k points), full set after 140 ms idle |
| `track.js` | **Picker**: scrubbable preview from a local object-URL, zoom/pan canvas, drag-to-box, parameter form. **Player**: original video + transparent HUD canvas (synced with `requestVideoFrameCallback`) + four linked charts (range, closing rate, TTC, confidence) with lost-interval shading and click-to-seek. Falls back to the annotated MP4 if the browser cannot decode the source codec |

### 3.2 API (`app.py`)
| Method & path | Purpose |
|---|---|
| `GET /api/config` | Presets, modes with `available/missing`, engine status |
| `POST /api/jobs` | Reconstruction job (multipart: video + mode/quality/filters). Validates every field; `409` if engines missing |
| `POST /api/track` | Tracking job: video + normalised target box, `t0/t1`, target size, HFOV, horizon, crop, render flag |
| `GET /api/jobs` · `GET /api/jobs/{id}` | List / detail (+ artifact list) |
| `GET /api/jobs/{id}/log?offset=` | Incremental log tail |
| `POST /api/jobs/{id}/cancel` · `DELETE /api/jobs/{id}` | Cancel (kills process tree) / delete (only when finished) |
| `GET /api/jobs/{id}/files/{path}` | Result files; path-traversal checked; `*.json` > 32 KiB gzip-encoded when the client accepts it |
| `GET /api/jobs/{id}/source` | Original upload with HTTP Range support (video seeking in the HUD player) |

Uploads are streamed in 8 MiB chunks, with disk writes pushed to a thread pool so the event loop stays free. No authentication: **bind to loopback only**.

### 3.3 Job engine (`jobs.py`, `runner.py`)
* `JobStore`: one folder per job; `job.json` written atomically (tmp + replace); log appended with `\n` newlines; `list()` caches parsed files by `mtime_ns` so UI polling re-reads only changed jobs.
* `Worker`: single daemon thread, FIFO queue, per-job `CancelToken`. States: `queued → running → done | failed | cancelled | interrupted`.
* `runner.run()`: streams stdout/stderr into the job log, checks the token between lines, kills the whole process tree on cancel (`taskkill /T` on Windows, process group on POSIX). Measured cancel latency during COLMAP: **0.6 s**, no orphans.

### 3.4 Data on disk
```
data/<job id>/
  job.json  log.txt
  source/<video>            original upload
  frames/00001.jpg …        kept frames (reconstruction modes)
  colmap/ database.db sparse/ txt/
  undistorted/  brush_dataset/ (hard-linked images)  brush_out/  openmvs/
  out/                      everything the UI can download
      report.json frame_table.json samples/*.jpg                  (footage report)
      sparse.ply scene.json gaussian.ply dense.ply mesh.ply textured_mesh.zip
      track.json track.csv annotated.mp4                          (tracking)
```
`track.json` schema (v1): `meta` (video size, fps, crop, working size, `f_px`, HFOV, target size, taus, state names, disclaimer), `summary`, `cols` (column-oriented per-frame arrays: `t x y w h conf state ego rng spd vs hz cls ttc az el` causal, plus `x_s y_s rng_s spd_s vs_s cls_s ttc_s` RTS-smoothed), `pred` (per horizon second: `x y rng size`). Coordinates are normalised to the **full frame**.

---

## 4. Reconstruction pipeline (unchanged in concept from v0.1)

```mermaid
flowchart LR
  V[Video] --> PR[probe]
  PR --> EX["extract @ ≤preset fps<br/>FFmpeg or OpenCV"]
  EX --> FL["filter: blur (Laplacian var)<br/>duplicates (mean abs diff)"]
  FL --> OV["overlap hint (ORB)"] --> RP[report.json + samples]
  FL --> CM["COLMAP: SIFT (CPU) → matcher → mapper"]
  CM --> BEST["largest sparse model → TXT"]
  BEST --> SC["sparse.ply + scene.json + trajectory"]
  BEST --> UD[undistort]
  UD --> BR["Brush → gaussian.ply"]
  UD --> MV["OpenMVS: Interface → Densify → Reconstruct → Texture"]
```
Quality presets cap frames (200/500/900), sampling (1/2/3 fps), edge (1280/1920/2560 px) and Brush iterations (7 k/15 k/30 k). COLMAP flag names differ across releases, so the wrapper reads `-h` output and picks `FeatureExtraction.*` vs `SiftExtraction.*` at run time; Brush's iteration/export flags are detected the same way. Frame sampling is reduced automatically for long clips to respect the frame budget.

Layout mapping is an *unaligned orthographic projection* of the sparse model, not a measured floor plan. All monocular outputs have arbitrary scale.

---

## 5. Target tracking — concept and algorithm

**Purpose.** Given recorded footage and a target the user outlines once, follow it through the clip and estimate, *from vision alone*, how it moves relative to the camera: bearing, time-to-contact and — if the user supplies the target's real size and the camera's field of view — range, speed, vertical speed and closing rate, with a short predicted path and a lock-confidence readout (the layout shown in the reference reel, rebuilt as a passive analysis tool).

**Scope guard.** The module analyses recorded video and emits numbers and overlays. It has no flight-controller interface and produces no steering, guidance or control commands. All values are camera-relative estimates, not absolute or GPS-referenced.

### 5.1 Per-frame pipeline

```mermaid
flowchart TB
  F["frame (working res ≤ 960 px, gray)"] --> E["1 Ego-motion<br/>LK flow on background corners → RANSAC similarity A(prev→cur)"]
  E --> C["C(cur→ref) = C·A⁻¹"]
  C --> K1["2 Kalman predict  [x y u vx vy du]"]
  K1 --> M["3 Multi-scale NCC match around prediction<br/>3 scales × (adaptive + anchor template)<br/>sub-pixel position · sub-step size (parabola)"]
  M -->|score ≥ gate| K2["Kalman update"]
  M -->|else| CO["coast: velocity decay, wider search"]
  K2 & CO --> PH["4 Physics: R · CLS · lateral · TTC"]
  PH --> PR["5 Prediction +1…+N s"]
  K2 --> RTS["6 offline RTS smoother → *_s columns"]
```

1. **Ego-motion compensation.** Corners (`goodFeaturesToTrack`, ≤260) are tracked with pyramidal Lucas–Kanade, excluding the target neighbourhood and a *static-overlay mask* (pixels whose temporal std over 24 sampled frames is < 4 — letterbox bars, burned-in UI). `estimateAffinePartial2D` (RANSAC, 2 px) gives the background similarity `A`. Accumulating `C ← C·A⁻¹` maps current-frame pixels into a camera-motion-free **reference frame**; the filter runs there, so the target's velocity is *relative to the scene*, not contaminated by camera rotation.
2. **State model.** Kalman filter on `[x, y, u, vx, vy, du]` with `u = ln(apparent size)`, constant-velocity, continuous white-noise-acceleration process noise (σ_a = 160 px/s² position, 0.08 /s² log-size), Joseph-form update, per-frame `dt` from decoded timestamps (nominal-rate fallback if timestamps are unreliable). Measurement noise scales with `1/confidence`.
3. **Measurement.** `TM_CCOEFF_NORMED` of the current template (slowly adapted, α = 0.08, only when score > 0.78) and the immutable anchor template at three log-scales (±4 %). The best scale and position are refined by parabolic interpolation, giving continuous size — essential because closing rate is the *derivative* of size and staircase quantisation otherwise makes it spiky. Search radius = 2.5σ + v·dt + 0.75·size, widened while lost.
4. **Lock state machine.** `LOCKED` (score ≥ 0.65) → `DEGRADED` (≥ 0.50, still updates) → `COAST` (≤ 2 s, predict only, velocities decay with τ = 0.6 s / 0.4 s) → `LOST`. Re-acquisition uses the anchor template over a growing window; candidates *near* the prediction need only the normal threshold, far ones need 0.70. State is sanitised every step (size and velocity clamps, non-finite reset, position held within the frame ±25 %) — this guard came from a real crash where coasting extrapolated log-size exponentially.
5. **Physics.** With target size `S` (m) and focal length `f = W / (2·tan(HFOV/2))` (px, of the *visible video area*):

   | quantity | formula |
   |---|---|
   | range | `R = S·f / size_px` |
   | closing rate | `CLS = −dR/dt = R·du` (positive = approaching) |
   | lateral / vertical rel. velocity | `v = (v_px / f)·R` in current camera axes (`V/S` is camera-up, not gravity-up) |
   | relative speed | `√(CLS² + v_h² + v_v²)` |
   | time-to-contact | `τ = 1/du` — needs neither `S` nor `f` |
   | bearing | `az = atan((x−cx)/f)`, `el = atan((cy−y)/f)` |

   Without a target size the app reports bearing and TTC only.
6. **Prediction.** `p(t+τ) = p + v·τ`, `u(t+τ) = u + du·τ`, mapped back to the current frame via `C⁻¹` (assumes a steady camera over the horizon); range at `τ` from the predicted size. The HUD draws +1 s/+2 s/+3 s markers.
7. **Smoothing.** After the pass, a Rauch–Tung–Striebel smoother produces the `*_s` columns used by the charts and CSV. The live HUD shows the causal (real-time-equivalent) values, so what you see is what an online system would have produced.

### 5.2 Pre-processing
* **Auto-crop**: temporal std map over 24 samples → bounding box of dynamic pixels; ignored if the chosen target lies outside it.
* Working resolution ≤ 960 px (`proc_side`), `INTER_AREA`.
* Sequential decode only; start via timestamp seek, per-frame timestamps from the container.

### 5.3 Verified accuracy (synthetic scene with exact ground truth)
Target of 3 m closing from 120 m at 10 m/s over a panning, rolling, noisy background (`tests/synth_track.py`):

| Quantity (t = 1–7 s, final code) | Median error | 90th percentile | Test limit (median) |
|---|---|---|---|
| Lock | 100 % locked, 0 lost events | — | > 90 %, 0 events |
| Range | **0.9 %** | 2.1 % | < 10 % |
| Closing rate, RTS-smoothed (true 10 m/s) | **0.17 m/s** (estimates span 9.3–11.4) | 0.69 m/s | < 2.5 m/s |
| Closing rate, causal / live HUD | 0.98 m/s | 3.75 m/s | — (converges after ≈ 3 s) |
| Time-to-contact | 12 % | 38 % | < 25 % |
| Lateral relative velocity | 0.43 m/s | 1.36 m/s | < 4 m/s |
| Image position | < 4 px | — | < 4 px |

Time-to-contact is the weakest quantity: it is `1/du`, so any noise in the size-rate is amplified.

### 5.4 Behaviour on real footage — important limits
The reference reel (a screen recording of an edited Instagram video, 1080×2376, 58 fps with duplicated frames) was used as a stress test. Findings:
* The pipeline runs to completion with honest reporting. On the clean aircraft-against-sky segment the tracker followed the aircraft with the HUD correctly overlaid, but lock was intermittent (`quality: partial`: 42 % locked, 35 % degraded, 2 lost events).
* Other stretches are un-trackable by construction: the reel applies editing zoom-ins, freezes on annotations, burns the vendor's own HUD/path lines over the aircraft and hard-cuts to a static page. A banking aircraft also changes appearance faster than a template matcher tolerates.
* A learned tracker (OpenCV `TrackerVit`, 715 KB ONNX from the OpenCV model zoo) was tried standalone on the same segment and failed in the same way, so it was **not** adopted and the model file was removed.
* **Use original footage, not screen recordings.** Digital zoom changes apparent size and is indistinguishable from approach; target size ≤ ~15 px, heavy motion blur, cuts and a loose target box all degrade lock. The summary's `quality` verdict (`good` / `partial` / `poor`) and the shaded lost intervals on the charts are there so numbers are never presented without their reliability.

### 5.5 Assumptions & known limitations
Monocular, single target, rigid-ish appearance; size and FOV supplied by the user (range/speed scale linearly with them); background assumed far enough that a similarity transform models camera motion (strong parallax near the camera breaks it); constant-velocity prediction; target ≥ ~10 px; no re-identification after long occlusion; `V/S` is camera-relative.

---

## 6. Performance & optimisation

Measured on the target machine (Ryzen-class CPU, Windows 11).

| Area | Change | Result |
|---|---|---|
| Frame filtering | Parallel thumbnail decode (thread pool) using JPEG DCT-domain reduced decode (×½/¼/⅛ while ≥ 640 px wide); kept frames **moved**, not copied | 200 × 2560×1440 JPEGs: **2.39 s → 0.22 s (≈ 11×)**, blur statistics identical (median 9734.3 both) |
| Duplicate test | `cv2.absdiff`+`mean` on uint8 thumbnails instead of int16 NumPy arithmetic | included above |
| Brush dataset | Hard-link images instead of copying | zero extra disk, instant (falls back to copy across volumes) |
| Upload | 8 MiB chunks, writes in a thread pool | event loop never blocked by disk I/O |
| Result delivery | Large JSON gzip-encoded on the fly; `scene.json`/`track.json` fetched once per view | fewer bytes over loopback/LAN |
| Project list | `mtime`-keyed parse cache | UI polling touches only changed `job.json` |
| Viewer | Inlined projection maths, typed arrays, depth buffer; LOD while dragging | 150 k points: **5.8 ms** full, **1.9 ms** while dragging (Chromium pane; previous implementation not timed) |
| Tracker | Working res ≤ 960 px, gray pipeline, 3-scale matching on small windows | **215 fps** (synthetic 640×480); ≈ **82 fps** on the 1080×2376 reel (1 182 frames in 14.4 s, crop + 508×960 working size) |
| Engines | COLMAP SIFT on CPU, Brush through WebGPU/Vulkan | no CUDA dependency; one job at a time avoids contention |

Not optimised (by design): COLMAP/Brush/OpenMVS run times are dominated by the engines themselves; automatic dual-GPU scheduling is not implemented.

**v0.4 performance pass** (every number measured before and after, same code otherwise):

| Area | Bottleneck found by profiling | Change | Result |
|---|---|---|---|
| Tracker ego-motion | `goodFeaturesToTrack` on every frame was ~70 % of tracking time | Corners carried frame to frame by the optical flow (KLT); re-detected only when < 130 survive or every 12 frames; RANSAC outliers and points on the target are dropped | Synthetic 640×480: **184 → 364 fps** end to end, all ground-truth tests and the back-test unchanged. Reel (1080×2376, 5 keyframes): **28 → 49 fps**, identical at 2 of 3 held-out checkpoints (the third is in a lost phase in both versions) |
| Liftoff → app frame | Python loop per sample (matrix → quaternion) | Vectorised Shepperd conversion | 30 min of 250 Hz telemetry: **822 → 166 ms**, exact to 1e-15, 180° cases checked |
| Large JSON responses | Re-gzipped on every request (16 MB dense preview: ~160 ms CPU each time) | Compress once, cache next to the job (outside `out/`) and flight logs, rebuilt when the source changes | Dense map fetch in the browser **281 → 50 ms** |
| New code that was already fast enough (left alone) | — | — | Back-test 42 ms per run; Liftoff replay import 9.5 ms for the largest file; features 27 ms for 96 k samples; dense PLY read 0.1 s for 241 k points; dense viewer 8.7 ms per frame (241 k points, 1348×720); FPV simulator 0.3 ms of JavaScript per frame; RL environment ~145 k steps/s |

Still the slowest parts: template matching while the target is lost (the search window grows), seeking for the overlay map on long-GOP video, and of course the reconstruction engines themselves.

---

## 7. Security & safety model
* Loopback only, no auth, no telemetry; documented as such. Do not expose the port.
* Upload extension allow-list, 20 GiB cap, strict parameter validation, job IDs must be alphanumeric, file serving is confined to the job's `out/` folder (and `source/` for the video); traversal attempts return 404 (tested).
* Subprocesses run with argument lists (no shell). Process trees are killed on cancel.
* Only trusted media should be decoded (FFmpeg/OpenCV parse untrusted containers).
* Tracking is analysis-only (see §5 scope guard).

---

## 8. Verification

| Evidence | Status |
|---|---|
| `python -m unittest discover -s tests` | **59 / 59 pass** (27 + 19 FPV/RL + 13 tracking-prediction/Liftoff/perf) (geometry, video, job store, worker, API, tracking physics, Kalman/RTS, ground-truth tracking, divergence regression, auto-crop) |
| `node --check` on all JS | pass |
| Real COLMAP 4.2.1 end-to-end (synthetic room, 60 frames) | 60/60 registered, 0.57 px reprojection error |
| Real Brush v0.3.0 end-to-end | produced a valid 8 669-splat `gaussian.ply` (300 steps; quality not assessed) |
| Cancellation against live COLMAP | 0.6 s, no orphans |
| Browser (built-in Chromium pane) | UI, library, viewer, tracking picker (simulated file + drag), job submission, HUD player and charts verified; no console errors |
| **Not verified** | real DJI O4 Lite footage, Ubuntu scripts, GPU used by Brush, mouse-driven viewer interactions, live Liftoff UDP telemetry from the running game (see §11) |

---

## 9. Roadmap / extension points
1. **Appearance backend interface** for the tracker (currently NCC): a learned tracker could be slotted behind `Tracker._match` — evaluate on *original* drone footage first (it did not help on the reel).
2. Treat digital-zoom segments explicitly (estimate global scale change from the background and remove it from `u`).
3. Multi-target tracking and re-identification.
4. Integrated Gaussian/mesh viewer (self-hosted SuperSplat), GLB export, metric scale calibration, floor-plan extraction (v0.2–v0.3 of the original roadmap).
5. Multi-video import, coverage heat-maps, GPU scheduling.
6. FPV/RL (see §10): vision-based policies from the recorded video, domain randomisation, a richer vehicle model (rotor dynamics, latency, sensor noise), multi-lap races, a real-aircraft-free "hardware-in-the-loop" interface only with explicit safety review.

---

## 10. FPV simulator, flight recorder and RL training (v0.3)

### 10.1 Why a built-in simulator
A web search found no mature, free, **browser-based** FPV sim that exposes its internal state. The candidates are Nexus FPV (webXOS, itch.io, beta), the CrazyGames "Drone Simulator" (keyboard only, not FPV physics) and Nanawing (Babylon.js, a flying wing, not a quad). The strong FPV sims (Liftoff, Velocidrone, FPV.SkyDive) are desktop programs. None of them lets a web app record the stick stream, vehicle state and environment, and none can host a policy trained against its own physics. So the app ships a small simulator of its own (software-rendered, no dependencies) designed so that **the same equations run in the browser and in the trainer**. These sims were not tested here; they are listed from search results.

```mermaid
flowchart LR
  subgraph Browser
    SIM["fpvsim.js: UI, input, camera, OSD, recorder"]
    CORE["fpvcore.js: dynamics, gate logic, observation, MLP policy"]
    AI["fpvai.js: flights, training form, charts"]
  end
  subgraph Backend
    FL["flights.py: data/flights/ID/ meta.json, log.json, video.webm"]
    SPEC["fpv/spec.json: single source of constants"]
    DYN["fpv/dynamics.py: batched numpy quad"]
    ENV["fpv/env.py: VecEnv, gates, rewards, resets"]
    PPO["fpv/ppo.py: PPO + behaviour cloning, torch CPU"]
    JOB["pipeline.run_training: cancellable subprocess"]
  end
  SIM --> CORE
  SPEC --> CORE
  SPEC --> DYN --> ENV --> PPO
  SIM -- "POST /api/flights" --> FL
  FL -- "obs/action pairs" --> PPO
  AI -- "POST /api/train" --> JOB --> PPO
  PPO -- "policy.json" --> CORE
```

### 10.2 Vehicle model (`spec.json`, `dynamics.py`, `fpvcore.js`)
Rate ("acro") mode quad, z-up world, body x forward / y left / z up, 50 Hz fixed step. Stick convention: roll+ = roll right, pitch+ = nose down (fly forward), yaw+ = turn right, throttle −1…1 → motor command 0…1.

| Element | Model |
|---|---|
| Angular rate | stick → expo curve (0.3) → max rate (7, 7, 4 rad/s) → first-order lag τ = 0.04 s |
| Thrust | motor command → first-order lag τ = 0.05 s → body-z acceleration = cmd · TWR · g, TWR = 4 (hover stick −0.5) |
| Translation | thrust vector − gravity − 0.25 · (v − wind), semi-implicit Euler |
| Attitude | quaternion integrated from body rates (exact exponential map) |
| Wind | steady vector + Ornstein-Uhlenbeck gusts (τ = 2 s) |
| Ground | a resting quad sits level; crash if impact speed > 3.5 m/s or tilt > 60° |
| Obstacles | axis-aligned pylons with a 0.2 m margin; a hit is a crash |
| Gates | ring of radius 0.6–1.7 m; counted when the path crosses the gate plane inside the ring |

**Angle (self-level) mode** is a pilot-side controller in `fpvcore.js` that turns tilt targets into rate sticks. The recorder stores both the raw sticks and the *effective* rate-stick action, so imitation data always lives in the policy's action space.

### 10.3 Flight recorder
Recording starts at **arm** ("from lift-off") and stops on disarm, crash or course completion. Per flight (`data/flights/<id>/`):

| File | Content |
|---|---|
| `log.json` | columnar, 50 Hz: time, raw sticks (4), effective action (4), position, velocity, quaternion, body rates, motor state, gate index, wind (3), armed |
| `video.webm` | the camera canvas via `captureStream` + `MediaRecorder` (VP9/VP8, about 2.5 Mbit/s), FPV view only |
| `meta.json` | course (gates, pylons, start), environment (wind, gust σ, gravity, the full simulator spec), input device and mode, policy id if AI-flown, events (gate / miss / crash / complete), summary computed server-side |

Each row holds the state **before** the logged action was applied, so row → action is a valid supervised example. Validation rejects missing, ragged or non-finite columns. `GET /api/flights/{id}/export.csv` gives a spreadsheet copy. Any flight can be replayed in the 3D view (FPV or chase camera) from the log.

Inputs: keyboard (throttle holds its position like a real stick), standard gamepads and USB RC transmitters through the Gamepad API (per-axis mapping and inversion, presets for Mode 2 gamepads, AETR and TAER radios, saved in `localStorage`).

### 10.4 Reinforcement learning
- **Task:** random point-to-point gate course (3–12 gates). Spawn 3–6 m before gate 0, on the ground (30 %) or airborne, with a random yaw offset. Optional wind, gusts and pylons.
- **Observation (23):** body-frame velocity/10, body rates/8, up vector, vector to the next gate/10, gate normal, vector to the gate after it/10, height/5, previous action. Everything is in the body frame, so the policy is yaw-invariant.
- **Action (4):** the four stick values, so a policy is flown through the same code path as a human.
- **Reward:** 3·progress toward the gate + 8·gate + 10·course − 10·crash − 0.005·step − 0.01·|Δaction|².
- **Algorithm:** PPO (GAE λ 0.95, γ 0.99, clip 0.2), 2×128 tanh actor and critic, 256 envs × 64 steps, curriculum from easy courses (large gates, gentle turns) to full difficulty over the first half of training. Optional **behaviour-cloning warm start** from recorded flights: `dataset.py` rebuilds observations from the logs exactly as the env produces them (asserted by a test).
- **Process model:** training is a child process (`python -m spatial3d.fpv.train`) launched by the worker, so it is cancellable (process-tree kill), never blocks the API and reports progress through `@@PROGRESS` lines.
- **Output:** `policy.json` (plain weights), `policy_best.json`, `progress.csv`, `summary.json` with the held-out evaluation. `fpvcore.js` runs the policy in the browser with the same maths (`FPVCore.Policy`).

### 10.5 Measured results (Ryzen 9 9950X3D, CPU only)
| Quantity | Value |
|---|---|
| Environment throughput | about 145 000 env-steps/s (256 envs) |
| 20 M-step run | 141 s. Held-out (100 fixed random courses, deterministic policy): **96 % completed, 5.87 / 6 gates, 4 % crashes, 9.2 m/s mean speed, 4.4 s per course** |
| 6 M-step run (started from the UI, 1-flight imitation warm start) | 58 s; 91 % completed, 5.66 / 6 gates, 4 % crashes |
| Hover-only baseline | 0.03 gates |
| Policy flown in the browser | trained in Python, completed a 6-gate course in 3.8 s of simulated time |
| JS ↔ Python parity | 500-step trajectory with wind, gate crossing and a ground crash: states agree to 1e-7, observations to 1e-7, policy outputs to 1e-6 |

### 10.6 Honest limits
- Results are **simulation-to-simulation**. The model is a simplified rigid body: no rotor dynamics, battery sag, ground effect, propwash, camera latency or sensor noise. Nothing here shows that a policy would fly a real aircraft, and the app has no vehicle interface.
- The policy sees exact state (gate positions, own velocity). A vision-only policy trained from the recorded video is **not** implemented; the video and logs are recorded so it can be a next step.
- Imitation from keyboard flights is a weak teacher. With a few short flights it adds almost nothing over RL from scratch; it needs many minutes of clean gamepad or radio data to matter.
- The renderer is software-projected (flat-shaded gates, pylons, grid ground): enough to fly and to record, not photorealistic. Texture and lighting randomisation would be needed before any learning from pixels.
- Browsers throttle `requestAnimationFrame` in background tabs. The sim then runs slower than real time (it deliberately does not catch up), so keep the tab in front while flying.
- Verified in a Chromium pane with scripted key events and a stubbed gamepad. A physical RC transmitter and the real-time feel of live keyboard flying were not tested here.

---

## 11. Gap audit against the three goals (v0.4)

The app was re-checked against what was asked for: **(1)** a 3D map from drone footage, **(2)** tracking objects in drone footage and predicting another drone's trajectory mid-flight, **(3)** collecting flight data from **Liftoff** sessions. The earlier build had misread (3) as "log flights from take-off in our own simulator". Gaps found, and what was done about them:

| Goal | Gap found | Fix | Evidence |
|---|---|---|---|
| 1 | Textured mesh / Complete scan never ran: the docs said OpenMVS had no Windows build, which was wrong (v2.4.0 publishes one) | Installed OpenMVS 2.4.0 into `tools\openmvs\` (auto-detected) | Complete scan on the synthetic room: 60/60 cameras, dense cloud 241 k points, mesh, `textured_mesh.zip` (OBJ+MTL+JPG), Gaussian PLY, all in one job |
| 1 | `TextureMesh` failed with OpenMVS 2.x (it writes the mesh only as PLY) | Pass the mesh with `-m`; OpenMVS log tails are copied into the job log on failure | `TextureMesh` exit 0, 13 s |
| 1 | Browser preview showed only the sparse SfM cloud | `scene_dense.json` / `scene_splat.json` previews; viewer toggles Sparse · Dense · Splat centres (dense by default) | 241 300-point dense preview renders in the browser |
| 1 | PLY reader mis-parsed OpenMVS clouds (per-vertex variable-length lists) | Reader walks list properties; sized type names (`uint32`, `float32`) | Dense cloud read in 0.08 s with bounds matching the sparse model |
| 2 | Predictions had no uncertainty and no measured accuracy | Covariance-propagated 95 % ellipses (calibrated on the clip's own back-test); every run back-tests +1/+2/+3 s forecasts (causal state at t vs smoothed state at t+τ) against a "stays put" baseline; optional capped constant-acceleration model | Synthetic target: constant velocity 0.39 target sizes at +1 s vs 0.99 for "stays put"; constant acceleration worse (0.81), so CV stays default |
| 2 | **False lock on the reel**: the tracker reported LOCKED / "good" while 400–600 px away from the aircraft, sitting on the vendor's burned-in HUD | Overlay map built from the tracked segment (not the whole montage); template matches overlapping burned-in overlays are rejected; identity check against the user's box (anchor NCC) downgrades LOCKED when the patch no longer resembles the target; motion-consistency check flags runs whose velocity predicts worse than standing still | Held-out hand-marked positions (2.2 / 3.7 / 5.2 s): old code 411 / 516 / 458 px off while claiming LOCKED; new code with keyframes 9 / 30 / 84 px (last one honestly COAST) |
| 2 | No way to recover through cuts and zooms | **Keyframes**: extra boxes at later times re-seed the tracker (hard measurement + re-inflated velocity uncertainty, so the RTS smoother stays valid) | Synthetic hard cut: median error 3–6 px with one keyframe vs > 3× worse without (unit test) |
| 2 | No view of the other drone's trajectory | Camera-relative top-down plot (metres) with track, now and +1/+2/+3 s predictions, when the target size is known | Renders in the result page |
| 2 | "Lost events" counted one-frame flickers (149 on the reel) | Count only coasting spells ≥ 0.2 s | — |
| 3 | Nothing read Liftoff at all | `liftoff.py`: (a) **decodes the replays Liftoff already saves**; (b) **live UDP telemetry recorder** (+ optional FFmpeg capture of the Liftoff window); (c) config installer for `TelemetryConfiguration.json` | All 11 replays on this PC (≈ 47 min of real flying) imported through the UI |
| 3 | No analysis of collected data | `features.py`: per-flight speed, g-load, impacts, rates, flips/rolls/inversions, stick usage, punch-outs, laps; comparison table and CSV | Feature table for all 11 sessions |

### 11.1 Liftoff replay format (decoded from the user's files)
`Recordings/<Race|FreeFlight|StuntMode>/*.xml` → `<stateLayout>POSITION_STICKS</stateLayout>` and base64 `<statesByte>`: 48-byte little-endian records at ≈ 10 Hz.

| Bytes | Content |
|---|---|
| 0–11 | position x, y, z (float32, Unity metres, y up) |
| 12–27 | rotation quaternion x, y, z, w (unit norm verified) |
| 28–31 | throttle 0…1 |
| 32–43 | yaw, pitch, roll sticks −1…1 |
| 44–47 | game time (s) |

Which stick column is which was identified by correlating each column with the body rotation rate about each axis across all 11 recordings (yaw ↔ up axis 0.93, pitch ↔ right axis 0.75, roll ↔ forward axis 0.89). After conversion to the app's convention every file shows positive stick→rate correlation (roll ≥ 0.68, pitch ≥ 0.44, yaw ≥ 0.85); the check is re-run on each import and stored as `axis_check`.

**Frames.** Unity is left-handed and y-up (body: right, up, forward). World: `p_app = A p_unity` with A swapping y and z. Attitude: `R_app = A · R_unity · Bᵀ`, with B mapping (right, up, forward) to (forward, left, up). Both A and B are reflections, so `R_app` is a proper rotation; a unit test round-trips simulated trajectories through Unity coordinates exactly.

### 11.2 Live telemetry
The recorder listens on `127.0.0.1:<port>` only and parses fields in the order of the config's `StreamFormat` (default: Timestamp, Position, Attitude, Velocity, Gyro, Input, Battery, MotorRPM = 97-byte packets, matching the one public description). Liftoff's attitude component order isn't officially documented, so the recorder picks the order under which the drone is upright at low speed and stores the choice. Packets that don't match the configured length are counted and reported, not guessed at. The optional video is an FFmpeg `gdigrab` capture of the window titled "Liftoff", with its start offset stored for alignment. All raw fields (including battery and motor RPM) are kept in `raw.json` next to the converted log.

**Not verified:** live packets from the running game. Liftoff is installed on this PC, but the telemetry config was not written to it and the game was not flown during this work. The recorder was tested end to end with an emulator that sends the documented packet layout, built from simulated flights with both quaternion orders. The first real session should be checked: is the "attitude order" sensible, are there zero "unparsable packets", and does the replay look right?

### 11.3 What Liftoff data is for
Liftoff's physics differ from the in-app simulator, so its flights are **not** offered for imitation learning (imitating them would teach the wrong vehicle). They are for analysis (features), for comparing pilots and sessions, and as (video + attitude + sticks) data for future vision-based work.

### 11.4 Tracking on the supplied reel, honestly
The reel is an edited screen recording (frozen annotated stills from 8–21 s, re-framed shots every 1–2 s after that, the vendor's own HUD drawn over the aircraft). The longest continuous chase is 0–7.9 s. On it, with one box the tracker still cannot follow the aircraft reliably; it now *says so* ("partial", mostly COAST) instead of claiming a lock. With five boxes (keyframes every ~1.5 s) it stays on the aircraft between marks until a hard manoeuvre. Prediction error on this clip is several target sizes at +1 s, and the calibrated ellipses are correspondingly large. Original, unedited onboard footage is needed to judge the tracker fairly.

---

## 12. GPU placement (v0.4.1)

**Policy:** all GPU work goes to **one** chosen card, by default the **Radeon AI PRO R9700**, so the RX 9070 XT (which drives the 4K display) stays free for games such as Liftoff. Set `SPATIAL3D_GPU` to part of an adapter name to choose another card, or to `cpu` for no GPU. `spatial3d/gpu.py` looks the card up **by name** in each API, because each numbers the cards differently (Vulkan and DirectX: 0 = RX 9070 XT, 1 = integrated Radeon, 2 = R9700). Every GPU path falls back to the CPU. The Engines tab shows the live assignment.

| Task | Runs on | Mechanism | Evidence (measured on this PC) |
|---|---|---|---|
| Brush (Gaussian splats) | **R9700** | `CUBECL_WGPU_DEFAULT_DEVICE=DiscreteGpu(n)`, where n is the R9700's position among discrete Vulkan GPUs (`WGPU_ADAPTER_NAME` is ignored by Brush 0.3.0) | Brush's default had been the **RX 9070 XT** (+1.28 GB, 89 % busy). In a Virtual tour job through the app: R9700 +1,154 MB, RX 9070 XT +59 MB (desktop noise) |
| FFmpeg frame extraction (decode) | **R9700** | `-hwaccel d3d11va -hwaccel_device <DXGI index>`; codecs without a hardware decoder fall back to software inside FFmpeg; a failure retries on the CPU | 30 s 4K60 HEVC at 80 Mbit/s: **15.2 → 4.6 s, CPU time 47 → 6.5 s**, JPEGs bit-identical to CPU decoding |
| Liftoff window video (encode) | **R9700** | gdigrab → `hwupload` → `h264_amf` on the R9700; libx264 fallback | 0.9 vs 1.2 CPU cores, files 3× smaller; 4K capture verified |
| COLMAP | CPU | GPU SIFT needs CUDA or an OpenGL context; the no-CUDA build crashes (exit 127) with `use_gpu=1` | CPU extracts 60 frames in 1.3 s |
| OpenMVS | CPU | The Windows GPU build is CUDA-only (NVIDIA) | — |
| Tracking | CPU | OpenCV D3D11 decode on the R9700 was **slower** (94 vs 109 fps on 4K HEVC, 250 vs 379 on the reel) and its frames are not pixel-identical | — |
| RL training | CPU | PyTorch is 56 % of training time, but no AMD GPU build of PyTorch exists for this Python (3.14) on Windows, and the network has about 20 k parameters | 1 M steps in 13.5 s |
| 3D viewer, FPV simulator | Browser (CPU drawing; the browser composites with its own GPU) | — | 8.7 ms / 0.3 ms per frame |

**Not controlled by the app:** which GPU Liftoff itself (or the browser) renders on. That's a Windows setting (Settings → System → Display → Graphics, per app).
