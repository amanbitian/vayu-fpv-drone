"""GPU placement: parsing, choosing the card by name, and CPU fallback."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from spatial3d import gpu, tools, video  # noqa: E402
from spatial3d.runner import CancelToken  # noqa: E402

VK = """Devices:
========
GPU0:
	apiVersion         = 1.4.349
	deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
	deviceName         = AMD Radeon RX 9070 XT
GPU1:
	deviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
	deviceName         = AMD Radeon(TM) Graphics
GPU2:
	deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
	deviceName         = AMD Radeon AI PRO R9700
"""


class SelectionTests(unittest.TestCase):
    def test_parse_vulkaninfo(self):
        d = gpu.parse_vulkaninfo(VK)
        self.assertEqual([(x["index"], x["type"]) for x in d], [(0, "discrete_gpu"), (1, "integrated_gpu"), (2, "discrete_gpu")])
        self.assertEqual(d[2]["name"], "AMD Radeon AI PRO R9700")

    def test_brush_index_counts_discrete_gpus_only(self):
        d = gpu.parse_vulkaninfo(VK)
        self.assertEqual(gpu.brush_env(d, "R9700"), {"CUBECL_WGPU_DEFAULT_DEVICE": "DiscreteGpu(1)"})
        self.assertEqual(gpu.brush_env(d, "9070"), {"CUBECL_WGPU_DEFAULT_DEVICE": "DiscreteGpu(0)"})
        self.assertEqual(gpu.brush_env(d, "Radeon(TM)"), {"CUBECL_WGPU_DEFAULT_DEVICE": "IntegratedGpu(0)"})
        self.assertEqual(gpu.brush_env(d, "RTX 5090"), {})          # not present -> Brush default
        self.assertEqual(gpu.brush_env(d, None), {})                # SPATIAL3D_GPU=cpu

    def test_ffmpeg_adapter_parsing_keeps_tm(self):
        line = "[D3D11VA @ 000001fd104d5480] Using device 1002:13c0 (AMD Radeon(TM) Graphics).\n"
        self.assertEqual(gpu.parse_ffmpeg_adapter(line), "AMD Radeon(TM) Graphics")
        self.assertEqual(gpu.dxgi_index([(0, "AMD Radeon RX 9070 XT"), (2, "AMD Radeon AI PRO R9700")], "r9700"), 2)
        self.assertIsNone(gpu.dxgi_index([(0, "AMD Radeon RX 9070 XT")], "R9700"))

    def test_env_override(self):
        with mock.patch.dict(os.environ, {"SPATIAL3D_GPU": "cpu"}):
            self.assertIsNone(gpu.preferred())
            self.assertEqual(gpu.brush_env(gpu.parse_vulkaninfo(VK)), {})
            self.assertEqual(gpu.ffmpeg_decode_args(), [])
        with mock.patch.dict(os.environ, {"SPATIAL3D_GPU": "9070"}):
            self.assertEqual(gpu.preferred(), "9070")


@unittest.skipUnless(tools.find("ffmpeg"), "ffmpeg not installed")
class FallbackTests(unittest.TestCase):
    def test_extraction_retries_on_cpu_when_gpu_decode_fails(self):
        import synth
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            vid = synth.render_video(d / "v.mp4", frames=60, size=(320, 240))
            info = video.probe(vid)
            logs = []
            bogus = ["-hwaccel", "no_such_accel"]                            # GPU path fails for sure
            with mock.patch.object(gpu, "ffmpeg_decode_args", return_value=bogus):
                frames = video.extract_frames(vid, d / "f", fps=5, max_dim=320, info=info, log=logs.append,
                                              token=CancelToken(), hard_cap=100)
            self.assertGreater(len(frames), 5)
            text = "\n".join(logs)
            self.assertIn("retrying with CPU decoding", text)
            self.assertNotIn("Falling back to OpenCV", text)


@unittest.skipUnless(os.name == "nt" and gpu.dxgi_index() is not None, "preferred GPU not present")
class OnThisMachineTests(unittest.TestCase):
    def test_gpu_decode_matches_cpu_decode(self):
        """Frames extracted with GPU decoding must equal CPU-decoded frames."""
        import cv2
        import numpy as np
        import synth
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            ff = tools.find("ffmpeg")
            src = synth.render_video(d / "v.mp4", frames=60, size=(640, 480))
            h264 = d / "v264.mp4"                         # a codec the GPU can actually decode
            import subprocess
            subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", str(h264)], check=True)
            info = video.probe(h264)
            a = video.extract_frames(h264, d / "gpu", fps=5, max_dim=640, info=info, log=lambda m: None,
                                     token=CancelToken(), hard_cap=100)
            with mock.patch.object(gpu, "ffmpeg_decode_args", return_value=[]):
                b = video.extract_frames(h264, d / "cpu", fps=5, max_dim=640, info=info, log=lambda m: None,
                                         token=CancelToken(), hard_cap=100)
            self.assertEqual(len(a), len(b))
            diff = max(float(cv2.absdiff(cv2.imread(str(x)), cv2.imread(str(y))).mean()) for x, y in zip(a, b))
            self.assertLess(diff, 0.5)


if __name__ == "__main__":
    unittest.main()
