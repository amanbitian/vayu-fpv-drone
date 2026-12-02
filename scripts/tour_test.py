import httpx, time, sys
with httpx.Client(base_url="http://127.0.0.1:8765", timeout=900) as c:
    with open("data/_synth_room.mp4","rb") as f:
        r = c.post("/api/jobs", files={"video":("room.mp4",f,"video/mp4")}, data={"mode":"tour","quality":"detail","iterations":"300","name":"brush-test"})
    r.raise_for_status(); jid=r.json()["id"]; print("job",jid, flush=True)
    last=""
    while True:
        j=c.get(f"/api/jobs/{jid}").json(); s=f"{j['status']} {j['stage']} {j['progress']:.0%}"
        if s!=last: print(s, flush=True); last=s
        if j["status"] in ("done","failed","cancelled"): break
        time.sleep(2)
    print(j["error"]); print([(a["path"],a["size"]) for a in j["artifacts"] if "samples" not in a["path"]])
    print(c.get(f"/api/jobs/{jid}/log").json()["text"][-2500:])
