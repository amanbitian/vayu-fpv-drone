"""Submit a tracking job for a (box, t0, t1) selection - usage: reel_job.py video t0 t1 x y w h size_m hfov"""
import sys, time, json, httpx
v, t0, t1, x, y, w, h, size, fov = sys.argv[1:10]
with httpx.Client(base_url="http://127.0.0.1:8765", timeout=900) as c, open(v, "rb") as f:
    r = c.post("/api/track", files={"video": ("clip.mp4", f, "video/mp4")},
               data={"box_x": x, "box_y": y, "box_w": w, "box_h": h, "t0": t0, "t1": t1, "size_m": size,
                     "hfov_deg": fov, "crop": "auto", "render": "false", "name": "reel-aircraft"})
    r.raise_for_status(); jid = r.json()["id"]
    while True:
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "failed", "cancelled"): break
        time.sleep(1)
    print(jid, j["status"], j["error"]); print(json.dumps(j["summary"]))
