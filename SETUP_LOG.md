# Setup log — what was downloaded and installed (2026-12-02)

Everything below is **project-local** under `F:\Drishti3D\`; nothing was installed system-wide, no PATH/registry changes, no admin rights used. To undo: delete `.venv\` and `tools\`.

| What | Version | Source | Where | Size |
|---|---|---|---|---|
| Python venv + packages (`fastapi`, `uvicorn`, `python-multipart`, `opencv-python-headless`, `numpy`, `httpx`) | latest from PyPI | PyPI via pip | `.venv\` | — |
| FFmpeg + FFprobe (GPL shared build) | n8.1 | github.com/FFmpeg-Builds/FFmpeg-Builds releases | `tools\ffmpeg\` | 225 MB |
| COLMAP (no-CUDA Windows build) | 4.2.1 | github.com/colmap/colmap releases | `tools\colmap\` | 339 MB |
| Brush app | v0.3.0 | github.com/ArthurBrussee/brush releases | `tools\brush\` | 151 MB |

- Brush zip SHA256 was checked against the published `.sha256` file: match. FFmpeg and COLMAP publish no checksum files in those releases, so only their SHA256 was recorded: FFmpeg `DCEB001E…14CF`, COLMAP `C493D88C…86AE`.
- Original zips are kept in `tools\_downloads\` and can be deleted.
- ~~Not installed: OpenMVS (no official Windows binary)~~ **Corrected later:** OpenMVS does publish Windows builds; v2.4.0 was installed (see below).
- The server was started for testing and has been stopped. Only two small synthetic test videos remain in `data\` (they regenerate automatically).

## Added in the gap audit (2026-12-02)
- **OpenMVS v2.4.0, Windows x64 (non-CUDA)**, `OpenMVS_Windows_x64.zip` (21 MB) from github.com/cdcseacave/openMVS releases → `tools\openmvs\` (zip kept in `tools\_downloads\`). SHA256 `0c31660c…2167` (no published checksum to compare against). Project-local; nothing system-wide. Undo: delete `tools\openmvs\`.
- **Liftoff:** nothing was written to Liftoff's folder. The app *can* write `TelemetryConfiguration.json` there, but only when you press *Enable telemetry in Liftoff* (it backs up any existing file). Your 11 saved replays were **read** and imported as copies into `datalights\` (≈ 47 min of flight). The originals are untouched.
- Test jobs from this round were deleted. Three demo projects were kept: *complete-scan check* and the two *reel chase 0-7s* tracking runs (they contain a copy of the supplied reel). Delete them from the Project library if not wanted.

## Added for the FPV simulator / RL work (2026-12-02)
- **PyTorch 2.15.0 (CPU build, `cp314` wheel, ~123 MB)** from `download.pytorch.org/whl/cpu`, installed into `.venv\` only (no GPU build, no system changes). It is used solely for RL training and is optional: without it the app runs and the training form is disabled. `requirements-rl.txt` lists it. The downloaded wheel (temp folder) was deleted after install.
- No other downloads. Test data created while verifying (4 test flights and one training job) was deleted from `data\`; a `.claude\launch.json` preview config was added.
- To undo: `.\.venv\Scripts\python -m pip uninstall torch`.

## Added later (target-tracking work)
- **OpenCV TrackerVit model** (`object_tracking_vittrack_2023sep.onnx`, 715 KB, from github.com/opencv/opencv_zoo) was downloaded to `models\` for a trial, did not help on the test clip, and was **deleted**. SHA256 was `2990f0b7…e91d`. Nothing from it remains.
- No other packages or tools were installed. Test job folders created during development (about 560 MB, including copies of the supplied reel) were deleted from `data\`; the supplied video itself was only read, never modified or moved.
