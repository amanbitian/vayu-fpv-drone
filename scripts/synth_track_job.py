import sys, time, json, math
sys.path.insert(0, "tests")
import httpx, synth_track as st
from pathlib import Path
v = Path("data/_synth_track.mp4"); st.render(v, dur=8.0, size=(960, 720))
# the synthetic scene is defined for f=500 px at 640 wide; at 960 px wide scale focal accordingly
import cv2
bx, by, bw, bh = st.initial_box((960, 720))
with httpx.Client(base_url="http://127.0.0.1:8765", timeout=600) as c, open(v, "rb") as f:
    r = c.post("/api/track", files={"video": ("synthetic_target.mp4", f, "video/mp4")},
               data={"box_x": bx, "box_y": by, "box_w": bw, "box_h": bh, "size_m": 3.0,
                     "hfov_deg": math.degrees(2*math.atan(480/500)), "crop": "none", "render": "true", "name": "synthetic-target"})
    r.raise_for_status(); jid = r.json()["id"]; print("job", jid)
    while True:
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "failed", "cancelled"): break
        time.sleep(1)
    print(j["status"], j["error"]); print(json.dumps(j["summary"]))
    print([(a["path"], a["size"]) for a in j["artifacts"]])
