# Spatial3D · Local mapping studio v0.1

A runnable local-first MVP for converting drone or handheld videos into reconstruction datasets, sparse maps, camera trajectories, Gaussian splats and textured meshes. No cloud APIs, telemetry, accounts or CDN assets. Browser interface + FastAPI backend + one sequential worker. External reconstruction binaries are not bundled.

## Quick start — Ubuntu 24.04

```bash
sudo apt update
sudo apt install python3-venv ffmpeg colmap
chmod +x start.sh
./start.sh
```
Open **http://127.0.0.1:8765** in Chrome/Edge/Firefox. Select an original video, choose Footage check, select Draft, and start. Open Project library to see progress, sample frames, reports, and exports. Start with 60–120 seconds of footage with slow camera translation, static surroundings, overlapping viewpoints and bright lighting. Use prop guards indoors or record with a handheld camera. Screen recordings and cuts are not suitable for physical reconstruction.

### Windows

Install Python 3.11–3.13, then run `.\start.ps1` (creates `.venv`, installs requirements, starts the server). Engines are found on PATH **or** inside the project's `tools/` folder (searched recursively, so unzip portable releases there):

```
tools/ffmpeg/**/bin/ffmpeg.exe     tools/colmap/bin/colmap.exe     tools/brush/brush_app.exe
```

Without FFmpeg the footage pipeline falls back to OpenCV, so Footage analysis always works. Portable downloads: [FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds/releases), [COLMAP releases](https://github.com/colmap/colmap/releases) (`colmap-x64-windows-nocuda.zip` is right for AMD GPUs), [Brush releases](https://github.com/ArthurBrussee/brush/releases). OpenMVS publishes Windows builds ([releases](https://github.com/cdcseacave/openMVS/releases), `OpenMVS_Windows_x64.zip`): unzip into `tools/openmvs/`.

Manual start: `.\.venv\Scripts\python -m uvicorn spatial3d.app:app --host 127.0.0.1 --port 8765 --workers 1`

## Target tracking (new section)

Open the **Target tracking** tab, load a clip, scrub to a frame where the target is visible and drag a tight box around it (wheel zooms, Shift-drag pans). Optionally give the target's real size (m) and the camera's horizontal FOV to get range, relative speed and closing rate; without them you still get bearing and time-to-contact. The job appears in the Project library with a live HUD over your video (target brackets, TARGET panel, +1/+2/+3 s predicted path, trail, lock confidence), linked charts, `track.json`, `track.csv` and an optional annotated MP4.

If the target is lost after a cut, zoom or hard manoeuvre, scrub to that moment and draw the box again: every extra box is a **keyframe** that re-seeds the tracker. Each result includes a **prediction back-test**: how far the +1/+2/+3 s forecasts landed from where the target really went, compared with a "stays put" baseline. The HUD draws 95 % uncertainty ellipses calibrated on that back-test, and with a target size a top-down plot shows the other drone's track and predicted path relative to the camera. Burned-in overlays are excluded from matching, and a run whose motion doesn't beat "stays put" is flagged as a probable false lock.

It is a **passive analysis** tool for recorded video: values are camera-relative monocular estimates, never absolute, and nothing controls a vehicle. Use original footage rather than screen recordings; digital zoom, cuts, burned-in overlays and very small or blurred targets reduce lock, and the result page states a `good / partial / poor` quality verdict. Algorithm, assumptions and measured accuracy are in `ARCHITECTURE.md`.

## Liftoff sessions (data collection)

Open **Fly & log → Liftoff (Steam) sessions**. Two ways to collect data:

1. **Replays Liftoff already saved.** The app finds Liftoff's data folder (`%USERPROFILE%\AppData\LocalLow\LuGus Studios\Liftoff`), lists every saved race, free-flight and stunt replay, and imports the ones you tick: position, attitude and all four sticks at ~10 Hz, converted to the same flight format as the simulator. Your files are only read.
2. **Live telemetry.** *Enable telemetry in Liftoff* writes `TelemetryConfiguration.json` into that folder (any existing file is backed up; *Remove config* undoes it). Liftoff then streams timestamp, position, attitude, velocity, gyro, sticks, battery and motor RPM to `127.0.0.1` over UDP. Press *Start recording*, fly, press *Stop & save*. Tick *Capture the Liftoff window as video* to record the game window with FFmpeg alongside.

Every flight gets **Features** (speed, g-load, impacts, roll/pitch/yaw rates, flips, rolls, inversions, stick usage, punch-outs, laps), a **Compare features** table across flights, a CSV of all features, and a 3D replay of the flown path. Liftoff flights are not used for imitation training because the physics differ from the in-app simulator.

## Fly & log (browser FPV simulator + flight recorder)

Open **Fly & log**. Press **Space** to arm, raise the throttle with **W** (it stays where you leave it, like a real stick; **H** jumps to hover) and fly through the gates with the arrow keys and **A/D**. A gamepad or USB RC transmitter works too: pick the preset (Mode 2 gamepad, AETR or TAER radio) and adjust the axis mapping if needed. **V** switches between FPV and chase camera, **M** between Angle (self-levelling) and Acro (rate) mode, **R** resets.

Everything is recorded from lift-off: the camera video (WebM), your stick inputs, the full vehicle state at 50 Hz and the environment (course, pylons, wind, gusts). Flights are saved when you disarm, crash or finish the course, listed under *Recorded flights* and can be replayed in 3D, downloaded as CSV/WebM, or used for training. Keep the tab in front while flying (browsers slow background tabs).

## AI training (reinforcement learning)

Open **AI training**, choose a length (the Strong preset, 20 M steps, takes about 2½ minutes on a modern CPU) and start. A PPO agent learns to fly random gate courses in the same simulator physics, optionally warm-started from your recorded flights. The job appears in the Project library with a live learning curve; when it finishes, *Fly this policy in the simulator* loads `policy.json` into the browser and the **AI autopilot** flies it. Requires PyTorch (`pip install -r requirements-rl.txt`, CPU build: `pip install torch --index-url https://download.pytorch.org/whl/cpu`); the rest of the app works without it.

Results are simulation-to-simulation only (see `ARCHITECTURE.md` §10.6); the app has no interface to a real vehicle.

## Modes and status

| Mode | Engines | Outputs | Preview |
|---|---|---|---|
| Footage check | FFmpeg/FFprobe, OpenCV | JSON, sample JPEGs | Browser |
| 3D point cloud | + COLMAP | sparse.ply, scene.json | Interactive sparse cloud |
| Photorealistic tour | + Brush | gaussian.ply, sparse outputs | Open Gaussian PLY in local Brush |
| Textured 3D model | + OpenMVS | dense.ply, mesh.ply, textured_mesh.zip (OBJ+MTL+texture) | Dense cloud in browser; textured mesh in Blender/OpenMVS |
| Layout / flight path | + COLMAP | sparse.ply, scene.json | Orthographic XYZ projections, camera path |
| Complete reconstruction | All | Both branches | Same viewers as above |

**Important:** Layout mode is an unaligned projection, not an automatically segmented or measured architectural floor plan. All monocular outputs have an arbitrary global scale until calibrated. Camera trajectory is offline SfM, not real-time SLAM. A Gaussian PLY is not a printable mesh. No automatic room segmentation, collision maps, GLB conversion, georeferencing, real-time navigation or metric scale calibration in v0.1. True photorealistic/mesh preview is external; the built-in preview is sparse geometry only.

## Engine setup for AMD / dual GPUs

- [COLMAP CLI](https://colmap.github.io/cli.html): CPU SIFT extraction and matching; both older `SiftExtraction.use_gpu` and newer `FeatureExtraction.use_gpu` flags are detected. Ubuntu package version can vary. Dense COLMAP PatchMatch is not used because it usually requires CUDA.
- [Brush releases](https://github.com/ArthurBrussee/brush/releases): download a Linux native release for your platform. Put `brush` or `brush_app` on PATH (or set `SPATIAL3D_BRUSH=/absolute/path/to/brush_app`). Confirm `brush --help` works. CLI changes across releases; app detects common iteration flags and `--export-path` at runtime. Verify your Vulkan setup (`vulkaninfo --summary`, install `vulkan-tools` if needed). Brush uses WebGPU-compatible technology, not CUDA. Use `MESA_VK_DEVICE_SELECT` or your Vulkan driver's selection controls if necessary; inspect Brush logs to confirm actual GPU. The app does not guarantee R9700 selection or multi-GPU training. For manual training, open the job's `brush_dataset/` in native Brush. Install ROCm only if another workload needs it; Brush does not require ROCm for its WebGPU path.
- [OpenMVS](https://github.com/cdcseacave/openMVS) / [Usage](https://github.com/cdcseacave/openMVS/blob/develop/docs/wiki/Usage.md): install/build a CPU-capable release (CUDA optional; set `-DOpenMVS_USE_CUDA=OFF` if supported by the chosen version). Add `InterfaceCOLMAP`, `DensifyPointCloud`, `ReconstructMesh`, `TextureMesh` to PATH. App uses documented default filenames; verify with your installed version. CPU dense reconstruction can take substantial time and RAM. If the texture step fails, earlier sparse/dense/mesh outputs are preserved.
- [Blender](https://www.blender.org/) or OpenMVS Viewer for meshes. For an integrated photorealistic browser viewer in a future version, use [SuperSplat Viewer](https://github.com/playcanvas/supersplat-viewer) self-hosted; v0.1 does not install or embed it.

**GPU choice:** all GPU work (Brush training, FFmpeg hardware decoding, Liftoff video encoding) runs on one card: the Radeon AI PRO R9700 by default, so the display/gaming GPU stays free. Set `SPATIAL3D_GPU` to part of another adapter name, or `SPATIAL3D_GPU=cpu`, and restart. The Engines tab shows what runs where. COLMAP, OpenMVS, tracking and RL training stay on the CPU (see ARCHITECTURE.md section 12 for the measurements).

Override binary locations via `SPATIAL3D_FFMPEG`, `SPATIAL3D_FFPROBE`, `SPATIAL3D_COLMAP`, `SPATIAL3D_BRUSH`, `SPATIAL3D_INTERFACECOLMAP`, `SPATIAL3D_DENSIFYPOINTCLOUD`, `SPATIAL3D_RECONSTRUCTMESH`, `SPATIAL3D_TEXTUREMESH`. Restart app after environment changes. Tool readiness checks presence, not functional GPU compatibility.

## Architecture

```
Browser (HTML/CSS/JS, no dependencies)
  -> FastAPI multipart upload + validated parameters
  -> disk-backed job metadata + single FIFO worker
  -> FFprobe / FFmpeg / OpenCV frame filtering
  -> COLMAP feature extraction -> matching -> mapper
  -> largest component -> sparse model + camera centers
      | -> undistort -> Brush -> Gaussian PLY
      | -> undistort -> OpenMVS -> dense PLY -> mesh -> texture ZIP
  -> local artifact downloads + sparse canvas viewer + log
```

Quality presets are capped at 200/500/900 extracted frames, sampling at up to 1/2/3 fps and maximum edge 1280/1920/2560 pixels respectively. On long clips, FPS automatically drops to respect the frame budget; splitting into overlapping clips is preferable to extreme undersampling. Brush target iterations 7k/15k/30k where flags are supported. Blur is Laplacian variance on a 320×180 thumbnail; duplicates use pixel mean absolute difference against the last accepted frame. Both are heuristics, not proof of overlap. Use a lower blur threshold if your textured scenes are rejected; raise it for motion blur. Default sequential matching window is 15 frames; exhaustive matches all pairs, potentially slow. Fisheye selection is opt-in; no calibrated O4 intrinsics are assumed.

Data defaults to `./data/<job id>/`; set `SPATIAL3D_DATA=/path/to/ssd/spatial3d` before starting to use a different volume. Source footage, selected frames and intermediate datasets remain on disk until deleting the job. Exports remain accessible even after a partial failure. Cancellation terminates active subprocess groups on Linux. Progress indicates coarse pipeline stage, not time remaining. Jobs persist across restart; interrupted jobs must be resubmitted. One server process only. No authentication; bind loopback only, do not expose publicly. No quota beyond 20 GiB per video or free-space enforcement; use ample disk space. Only trusted video files should be processed. Engine installs may require internet, but processing does not.

## Verification

`python -m unittest discover -s tests -v` runs geometry, video, job-store, worker and API tests (it renders its own synthetic textured-room footage via `tests/synth.py`). `node --check spatial3d/static/app.js spatial3d/static/viewer.js` checks JS syntax. `python scripts/e2e.py - pointcloud detail` runs a real end-to-end job against a running server (synthetic room if no video is given); `scripts/tour_test.py` and `scripts/cancel_test.py` exercise Brush and cancellation. See `TEST_RESULTS.md` for recorded results. A successful upload or good frame sharpness does not establish 3D accuracy.

## Next release priorities

1. Validate a room-scale real O4 capture end-to-end on AMD and record wall time, peak RAM/VRAM, registration rate and held-out rendering quality.
2. Embed self-hosted Gaussian and mesh viewer; add manual scale calibration and gravity alignment before measured floor plans.
3. Support multi-video import, loop closure matching, masks, project restart/retry, disk and resource telemetry, GLB export and robust engine compatibility checks.
4. Add floor/room segmentation, semantic objects and collision geometry only after reconstruction quality is established.
