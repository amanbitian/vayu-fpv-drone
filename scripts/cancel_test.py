import httpx, time
with httpx.Client(base_url="http://127.0.0.1:8765", timeout=120) as c:
    with open("data/_synth_room.mp4","rb") as f:
        jid=c.post("/api/jobs", files={"video":("room.mp4",f,"video/mp4")}, data={"mode":"pointcloud","quality":"detail","name":"cancel-test"}).json()["id"]
    while True:
        j=c.get(f"/api/jobs/{jid}").json()
        if "COLMAP" in j["stage"]: break
        time.sleep(0.3)
    print("cancelling during:", j["stage"]); t=time.time()
    print(c.post(f"/api/jobs/{jid}/cancel").status_code)
    while c.get(f"/api/jobs/{jid}").json()["status"] not in ("cancelled","failed","done"): time.sleep(0.2)
    print("final:", c.get(f"/api/jobs/{jid}").json()["status"], f"after {time.time()-t:.1f}s")
