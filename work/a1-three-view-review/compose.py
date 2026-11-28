"""Compose the exact published Worker views and robot recording on their verified timeline."""
import base64
import hashlib
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

DOWNLOADS = Path.home() / "Downloads"
SOURCE = DOWNLOADS / "InternData-A1-A基础操作-机械臂与人手对照.html"
CACHE = Path.home() / "Documents/Codex/artifacts/a1-three-view-review"
DATA = re.compile(rb'<script type="application/json" id="data">(.*?)</script>', re.S)
MEDIA = re.compile(rb'<script type="application/octet-stream" id="media-([^"]+)">([^<]+)</script>')
def digest(data):
    return hashlib.sha256(data).hexdigest()

def probe(path, frames, width):
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_packets",
        "-show_entries", "stream=width,height,time_base,start_pts,nb_frames,codec_type,r_frame_rate,sample_aspect_ratio:packet=pts,duration", "-of", "json", str(path)])
    report = json.loads(raw)
    [stream] = report["streams"]
    if (stream["width"], stream["height"], int(stream["nb_frames"]), int(stream["start_pts"])) != (width, 360, frames, 0):
        raise ValueError(f"Unexpected stream geometry or length: {path} {stream}")
    tick = Fraction(stream["time_base"])
    packets = sorted((int(x["pts"]), int(x["duration"])) for x in report["packets"])
    if len(packets) != frames or any(tick * pos != Fraction(i,30) or tick * duration != Fraction(1,30) for i,(pos,duration) in enumerate(packets)):
        raise ValueError(f"Timestamp mismatch in {path}")
    return stream

def compose(row, paths):
    k = row["key"]
    n = row["frames"]
    ego, front = paths[k], paths[k+"-front"]
    p = CACHE / "videos" / (k + ".mp4")
    sidecar = p.with_suffix(".json")
    profile = "hstack-640x360-30p-crf16-v1"
    v1, v2 = [row["config"]["views"][v] for v in (row["recorded_view"], "front")]
    if v1["robot_sha256"] != v2["robot_sha256"] or v1["frames"] != n or v2["frames"] != n:
        raise ValueError(f"Different robot recording or episode length: {k}")
    signature = [profile, v1["video_sha256"], v2["video_sha256"]]
    if p.exists() and sidecar.exists():
        previous = json.loads(sidecar.read_text())
        if previous["sources"] == signature and previous["sha256"] == digest(p.read_bytes()):
            return previous
    for source in (ego, front):
        probe(source, n, 1280)
    temp = p.with_suffix(".work.mp4")
    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-xerror","-y","-threads","2","-i",str(ego),
        "-threads","2","-i",str(front),"-filter_complex_threads","1","-filter_complex",
        "[1:v]crop=640:360:640:0[front];[0:v][front]hstack=inputs=2,setsar=1[triplet]",
        "-map","[triplet]","-an","-fps_mode","passthrough","-c:v","libx264","-preset","veryfast",
        "-crf","16","-threads","2","-pix_fmt","yuv420p","-profile:v","high","-g","30","-movflags","+faststart",str(temp)],check=True)
    probe(temp, n, 1920)
    receipt = dict(key=k, frames=n, sources=signature, sha256=digest(temp.read_bytes()), episode=row["episode"])
    os.replace(temp,p)
    sidecar.write_text(json.dumps(receipt))
    return receipt

def main():
    s = SOURCE.read_bytes()
    rows = json.loads(DATA.search(s)[1])
    expected = {r["key"]+suffix:r["config"]["views"][view]["video_sha256"] for r in rows
                for suffix,view in (("",r["recorded_view"]),("-front","front"))}
    assert len(expected)==2*len(rows)
    paths={}
    for folder in ("inputs","videos"):
        (CACHE/folder).mkdir(parents=True,exist_ok=True)
    for m in MEDIA.finditer(s):
        k=m[1].decode()
        if k not in expected:continue
        p=CACHE/"inputs"/(k+".mp4")
        video=base64.b64decode(m[2],validate=True)
        if digest(video)!=expected[k]:raise ValueError("Source hash mismatch: "+k)
        if not p.exists() or digest(p.read_bytes())!=expected[k]:p.write_bytes(video)
        paths[k]=p
    assert paths.keys()==expected.keys()
    del s
    (CACHE/"entries.json").write_text(json.dumps(rows,ensure_ascii=False))
    receipts={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        work=[pool.submit(compose,r,paths) for r in rows]
        for f in as_completed(work):
            receipt=f.result();receipts[receipt["key"]]=receipt
            if len(receipts)%10==0:print(f"Completed {len(receipts)}/{len(rows)}",flush=True)
    (CACHE/"index.json").write_text(json.dumps(receipts))
if __name__=="__main__":main()
