# Verification record

## Run on the target machine (Windows 11, Python 3.12, RX 9070 XT + R9700) — 2026-12-02

- **Unit/API tests:** `python -m unittest discover -s tests` → 15 passed (geometry, COLMAP text parsing, PLY round-trip, video probe/extract/filter, duplicate detection, job store, restart → interrupted, worker run/fail/cancel, API validation, path traversal rejection, missing-engine blocking, full footage job over HTTP).
- **JavaScript:** `node --check` passed for `app.js` and `viewer.js`.
- **Real COLMAP 4.2.1 (no-CUDA build), end to end** on a synthetic textured-room flythrough (20 s, 800×600, Detail preset): 60 frames extracted via FFmpeg, 60 kept, **60/60 images registered (100%)**, 8,098 sparse points, mean reprojection error 0.571 px; `sparse.ply` and `scene.json` exported. Sequential matching, CPU SIFT.
- **Real Brush v0.3.0 (Virtual tour mode):** full chain video → frames → COLMAP → undistort → Brush ran to completion with `--total-steps 300` and exported `gaussian.ply` (8,669 splats, SH degree 3, header "Exported from Brush"). 300 steps only proves the integration and CLI flags, not splat quality. Which GPU Brush used was not verified.
- **Cancellation:** cancelling during COLMAP feature extraction stopped the job in 0.6 s with no orphaned `colmap` processes.
- **Browser (built-in Chrome pane):** UI loads, modes with missing engines are greyed with the reason, Project library shows jobs, footage report, sample frames, and the sparse viewer renders the reconstructed room; wheel zoom works; no console errors.
- **Short footage guard:** a 5 s clip at Draft (1 fps) yielded 5 frames and was correctly rejected with an actionable message.

### Added in v0.2 (target tracking + performance pass)
- **Tests:** 27 pass (was 15): adds Kalman/RTS, physics formulas, ground-truth tracking, API tracking endpoint (validation, gzip, HTTP Range), auto-crop, and a regression test for coasting divergence.
- **Ground truth (synthetic target, 3 m, 120 m → 40 m at 10 m/s, panning/rolling background):** 100 % lock; range median error 0.9 %; smoothed closing-rate median error 0.17 m/s; TTC median error 12 %; lateral velocity 0.43 m/s.
- **Real footage stress test (screen-recorded Instagram reel, 1080×2376, 58 fps with duplicated frames):** pipeline completes without errors, but reliable lock is only partial (aircraft segment: 42 % locked, 35 % degraded; whole-clip attempts mostly lost) because the reel contains editing zooms, frozen annotation frames, burned-in HUD lines and a hard cut. This surfaced two real bugs, both fixed: unbounded size extrapolation while coasting, and ego-motion locking onto static UI overlays. Not a validation of tracking on original drone footage.
- **Learned tracker (OpenCV TrackerVit) trial:** failed on the same segment; not adopted, model file removed.
- **Performance:** frame filtering 2.39 s → 0.22 s for 200 × 2560×1440 frames; tracker 215 fps (640×480) and ≈ 82 fps on the 1080×2376 reel; viewer 150 k points in 5.8 ms (1.9 ms while dragging).
- **Browser:** tracking picker (simulated file + box drag), job submission, HUD player and charts verified in the built-in Chromium pane.

### Added in v0.3 (FPV simulator, flight logging, RL training)
- **Tests:** 46 pass (27 earlier + 19 new): dynamics (hover holds altitude, stick directions, ground rules, unit quaternion), tracks, gate-pass/miss reward, obstacle crash, observation rebuilt from a logged flight equals the env's observation, flight API (round trip, validation, CSV, video, deletion), training-job validation, **a real training job through the API with an imitation warm start**, and **cancellation of a running training job**.
- **JS ↔ Python parity (node):** the browser core and the numpy trainer run the same 500-step scripted flight (wind, gate crossing, ground crash): states agree to 1e-7, observations to 1e-7, MLP policy outputs to 1e-6.
- **Learning:** 20 M steps in 141 s on the CPU (~145 k env-steps/s): 96 % of 100 held-out random 6-gate courses completed (5.87 gates, 4 % crashes, 9.2 m/s); hover-only baseline 0.03 gates. A 6 M-step job started from the UI finished in 58 s with 91 % success.
- **Browser (built-in Chromium pane):** simulator renders (FPV and chase view), scripted keyboard flight armed, recorded, passed a gate, crashed and saved with video; stubbed RC radio (AETR preset) mapped throttle/pitch correctly and was recorded as the pilot; training started from the UI, learning-curve chart drew, *Fly this policy* loaded the policy and the AI autopilot completed the 6-gate course in 3.8 s of simulated time; replay and playback controls worked.
- **Bugs found by this testing and fixed:** a `MAPS` initialisation-order crash on load; completed flights reporting n−1 gates (the log stores the pre-step gate index); the upload reading live state after an `await` (now snapshotted at flight end); the nav bar overflowing the page with six tabs; stale cached JS after upgrades (static files now revalidate).

### Added in v0.4 (gap audit against the three goals)
- **Tests:** 58 pass (46 + 12): prediction back-test beats "stays put" on a moving target with a valid calibrated covariance; a keyframe recovers the target after a 170 px hard cut (more than 3× lower error than without); the matcher refuses a burned-in copy of the target; keyframe/model API validation; Liftoff replay decoding against ground truth (positions to float32 precision, quaternions to 1e-5, sticks exact); frame-conversion round trip; respawn detection; 97-byte telemetry packet layout and truncated-packet rejection; the live UDP recorder with both quaternion orders; Liftoff API (status, import, de-duplication, path traversal refused, config install/backup/remove, live recording); flight features (flip count, inversions, punch-outs).
- **3D map:** OpenMVS 2.4.0 (Windows) installed. *Complete scan* on the synthetic room ran end to end: 60/60 cameras, 241 300-point dense cloud, mesh, textured OBJ zip (8.3 MB), Gaussian PLY, plus browser previews. Fixed two real bugs found by running it for the first time: TextureMesh needs `-m mesh.ply` with OpenMVS 2.x, and the PLY reader mis-read OpenMVS's per-vertex list properties.
- **Tracking, the supplied reel (0.3–7.4 s chase segment, hand-marked aircraft positions as ground truth):** the earlier version reported 91 % LOCKED / "good" while 411–516 px off the aircraft (it had jumped onto the vendor's burned-in HUD). After the fixes, with one box it reports "partial" and mostly COAST (still not on target: the montage is too hostile). With five boxes it is 9 / 30 / 84 px from the aircraft at held-out times, the last honestly marked COAST. On the synthetic target, constant-velocity prediction errs 0.39 target sizes at +1 s against 0.99 for "stays put".
- **Liftoff:** all 11 replays on this PC (≈ 47 min) decoded, imported through the UI, compared, and replayed in 3D. Stick axes verified per file (positive stick→rate correlation on every axis). Peak "g-load" of up to 94 g turned out to be crash impacts; impacts are now counted separately and flight g-load is 1.6–5.5 g at the 95th percentile.
- **Browser:** 3D-map layer toggle (dense default), tracking page (HUD ellipses, back-test table, top-down plot, keyframe count), multi-box keyframe picker (submission checked), Liftoff panel (import), features view and comparison table, Liftoff path replay.

### Performance pass (v0.4)
- **Tests:** 59 pass (adds a gzip-cache correctness and invalidation test).
- **Tracker:** KLT corner reuse, synthetic 184 → 364 fps; reel 28 → 49 fps. Ground-truth tests and back-test numbers are unchanged. On the reel, 2 of 3 held-out checkpoints are identical; at the third (5.2 s, after a hard turn) both versions have lost the aircraft. The old one coasted 84 px away, the new one accepted a weak "DEGRADED" match 265 px away.
- **Liftoff conversion:** vectorised, 822 → 166 ms for 450 k samples.
- **Large JSON:** compressed once and cached; dense-map fetch 281 → 50 ms.
- **Browser:** dense viewer 8.7 ms per frame (241 k points); FPV simulator 0.3 ms JavaScript per frame.

### GPU placement (v0.4.1)
- **Tests:** 65 pass. New ones cover Vulkan/DirectX parsing, choosing the card by name (discrete index), the `SPATIAL3D_GPU=cpu` override, CPU retry when the GPU decode path fails, and GPU-decoded frames matching CPU-decoded frames on this machine.
- **Brush:** confirmed it had been training on the RX 9070 XT. Now on the R9700: +1,154 MB on the R9700 versus +59 MB on the 9070 XT during a Virtual tour job.
- **FFmpeg decode on the R9700:** 3.3× faster and 7× less CPU on 4K HEVC, with identical frames.
- **Liftoff capture:** 4K window capture encoded with h264_amf on the R9700; valid file.
- **Measured and rejected for the GPU:** COLMAP GPU SIFT (crashes without CUDA/OpenGL), OpenCV GPU decode for tracking (slower, not pixel-identical), PyTorch on GPU (no AMD build for Python 3.14 on Windows).

### Not verified
- **Live Liftoff telemetry from the running game:** Liftoff is installed, but the telemetry config was not written and the game was not flown. The recorder is tested with an emulator that follows the one public description of the packet layout. The first real session should be checked (attitude order, zero unparsable packets).
- **FPV/RL:** a physical RC transmitter or gamepad (only a stubbed Gamepad API was used), real-time feel of live keyboard flying (the pane throttles animation in the background, so flights were advanced with a deterministic stepping hook), the listed third-party browser sims (not opened), vision-based policies (not built), and any transfer of a policy to real hardware (no such interface exists).
- ~~OpenMVS never executed~~ — resolved in v0.4 (OpenMVS 2.4.0 Windows build installed; mesh and complete modes run end to end, see below). Originally: those modes were disabled in the UI until the four OpenMVS tools are found.
- Real drone footage (DJI O4 Lite): only synthetic footage was reconstructed. Accuracy, scale, wall time, VRAM and held-out render quality on real footage are unmeasured.
- Drag-and-drop upload, orbit dragging and the XY/XZ/YZ buttons were not exercised in the browser by automation.
- Linux/Ubuntu path (`start.sh`, process-group cancellation) was not run on this machine.

## Earlier record (original v0.1 notes, different environment)

- Actual clip (not included): 58.50 s, 1080 × 2376, H.264; Draft preset extracted 58 frames, kept 53, rejected 5 consecutive near-duplicates and zero under the configured blur threshold. These values do not establish usable 3D overlap or capture coverage. (That clip is a portrait screen recording; the footage report now flags portrait video and weak overlap.)
