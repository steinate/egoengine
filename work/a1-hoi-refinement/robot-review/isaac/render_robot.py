"""Render the robot in the Worker shot, driving both sides with the same USD time samples."""

import json, os, subprocess, sys
from pathlib import Path

key = sys.argv[1]
here = Path(__file__).resolve().parent
out = here / key
sys.argv = [
    sys.argv[0],
    "--allow-root",
    "--/app/useFabricSceneDelegate=false",
    "--/app/hydraEngine/waitIdle=true",
    "--/rtx/post/aa/op=0",
]
from omni.isaac.kit import SimulationApp

app = SimulationApp(
    dict(
        headless=True,
        multi_gpu=False,
        width=640,
        height=360,
        renderer="RayTracedLighting",
        anti_aliasing=0,
    )
)
import omni.usd, omni.replicator.core as rep
import numpy as np
from PIL import Image
from pxr import Usd, Sdf

info = json.loads((out / "prep.json").read_text())
assert (
    max(v[0] for v in info["arm_fk_max_m_deg"].values()) < 0.005
    and max(v[1] for v in info["arm_fk_max_m_deg"].values()) < 1
), info
path = str(out / "comparison.usda")
ctx = omni.usd.get_context()
assert ctx.open_stage(path)
app.update()
while ctx.get_stage_loading_status()[2] > 0:
    app.update()
stage = ctx.get_stage()
sample = Usd.Stage.Open(path)
stage.SetEditTarget(stage.GetSessionLayer())
tr = []
for p in sample.Traverse():
    for name in ("xformOp:transform:review", "xformOp:transform:a1Replay"):
        a = p.GetAttribute(name)
        if a and a.GetNumTimeSamples():
            tr.append((a, stage.GetAttributeAtPath(a.GetPath())))
assert tr
views = {}
rep.orchestrator.set_capture_on_play(False)
ff = here.parents[2] / "egoengine/work/robodojo-human/media-bin/ffmpeg"
for name in ["Eye", "Side"]:
    cam = "/World/Review" + name
    if not stage.GetPrimAtPath(cam) or not stage.GetPrimAtPath(cam).IsActive():
        continue
    rp = rep.create.render_product(cam, (640, 360))
    ann = rep.AnnotatorRegistry.get_annotator("rgb")
    ann.attach([rp])
    proc = subprocess.Popen(
        [
            str(ff),
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "640x360",
            "-r",
            "30",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-g",
            "30",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / (name + ".part.mp4")),
        ],
        stdin=subprocess.PIPE,
    )
    views[name] = (rp, ann, proc)
import faulthandler, signal

faulthandler.register(signal.SIGUSR1, all_threads=False)
for _ in range(4):
    rep.orchestrator.step(rt_subframes=1, pause_timeline=True, delta_time=0.0)
for i in range(info["frames"]):
    with Sdf.ChangeBlock():
        for a, b in tr:
            b.Set(a.Get(Usd.TimeCode(i)))
    rep.orchestrator.step(rt_subframes=1, pause_timeline=True, delta_time=0.0)
    for name, (_, ann, proc) in views.items():
        rgb = np.ascontiguousarray(ann.get_data()[:, :, :3])
        assert rgb.shape == (360, 640, 3)
        proc.stdin.write(rgb.tobytes())
        if i in (0, info["frames"] // 2, info["frames"] - 1):
            Image.fromarray(rgb).save(out / (name + str(i) + ".jpg"))
    if i % 100 == 0:
        print("FRAME", i, flush=True)
for name, (_, _, proc) in views.items():
    proc.stdin.close()
    assert proc.wait() == 0
    (out / (name + ".part.mp4")).replace(out / (name + ".mp4"))
(out / "complete.json").write_text(json.dumps(info))
sys.stdout.flush()
os._exit(0)
