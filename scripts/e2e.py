"""End-to-end check against a running server.

usage: python scripts/e2e.py [video] [mode] [quality] [base_url]
Without a video it renders a synthetic textured 'room' flythrough.
"""
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

video = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "-" else None
mode = sys.argv[2] if len(sys.argv) > 2 else "pointcloud"
quality = sys.argv[3] if len(sys.argv) > 3 else "draft"
base = sys.argv[4] if len(sys.argv) > 4 else "http://127.0.0.1:8765"

if video is None:
    import synth
    out = ROOT / "data" / "_synth_room.mp4"
    out.parent.mkdir(exist_ok=True)
    if not out.exists():
        synth.render_video(out, frames=600, size=(800, 600))
    video = str(out)

with httpx.Client(base_url=base, timeout=600) as c:
    with open(video, "rb") as f:
        r = c.post("/api/jobs", files={"video": (Path(video).name, f, "video/mp4")},
                   data={"mode": mode, "quality": quality})
    r.raise_for_status()
    jid = r.json()["id"]
    print("job", jid)
    off, last = 0, ""
    while True:
        j = c.get(f"/api/jobs/{jid}").json()
        lg = c.get(f"/api/jobs/{jid}/log", params={"offset": off}).json()
        off = lg["offset"]
        stage = f"{j['status']} {j['stage']} {j['progress']:.0%}"
        if stage != last:
            print(stage)
            last = stage
        if j["status"] in ("done", "failed", "cancelled"):
            break
        time.sleep(1.5)
    print(json.dumps(j["summary"], indent=2))
    if j["error"]:
        print("ERROR:", j["error"])
        print(c.get(f"/api/jobs/{jid}/log").json()["text"][-3000:])
    print("artifacts:", [(a["path"], a["size"]) for a in j["artifacts"]])
    sys.exit(0 if j["status"] == "done" else 1)
