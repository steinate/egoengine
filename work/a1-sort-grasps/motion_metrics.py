"""Measure the same joints, frames and camera-independent physical units in both versions."""

from extract_mesh import ROOT, RUN, REG, Rig, read, write, skin_points
from joints import logrot
import numpy as np, sys


def stats(p):
    acc = np.diff(p, n=2, axis=0)
    v = np.linalg.norm(acc, axis=-1) * 1000
    return dict(
        p95_mm_per_frame2=float(np.percentile(v, 95)),
        peak_mm_per_frame2=float(v.max()),
        rms_mm_per_frame2=float(np.mean(v * v) ** 0.5),
    )


def measure(k):
    dr = ROOT / "final" / k
    r = read(dr / "recipe.json")
    h = Rig(RUN)
    out = {}
    for tag, p in [
        ("before", ROOT / "seed" / k / "worker.npz"),
        ("after", dr / "worker.npz"),
    ]:
        z = np.load(p)
        g = h.fk(z["local"], z["world_transform"])
        row = {}
        out[tag] = row
        for side in "LR":
            w = g[:, h.idx(side + "_Hand"), :3, 3]
            j = g[:, h.idx(side + "_Forearm"), :3, 3]
            tips = skin_points(RUN, side, g)
            row[side] = dict(wrist=stats(w), elbow=stats(j), fingertips=stats(tips))
        for e in r["events"]:
            b = e["start"]
            end = e["end_exclusive"]
            inv = np.linalg.inv(
                np.load(ROOT / "profiles" / k / (e["object"] + ".npz"))["T"][b:end]
            )
            tips = skin_points(RUN, e["side"], g[b:end])
            local = tips @ inv[:, :3, :3].transpose(0, 2, 1) + inv[:, None, :3, 3]
            row[e["object"]] = dict(
                fingertips_world=stats(tips), fingertips_object=stats(local)
            )
    write(dr / "motion-metrics.json", out)


if __name__ == "__main__":
    measure(sys.argv[1])
