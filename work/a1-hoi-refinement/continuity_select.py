"""Limit collision repairs to their affected time windows, blending native joint rotations."""

import sys, json
import numpy as np
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from continuous import HERE, Hand, Human, metrics, ease
from continuity_refit import blend
from validate import validate
from interaction import inspect
from windows import windows


def selective(key):
    src = HERE / (key + "-continuous")
    other = HERE / (key + "-clear-motion")
    out = HERE / (key + "-local-motion")
    out.mkdir(exist_ok=True)
    w = dict(np.load(src / "worker.npz"))
    r = np.load(other / "worker.npz")["local"]
    info = json.load(open(src / "retarget.json"))
    report = json.load(open(src / "motion.json"))
    depth = np.load(src / "depth-trace.npz")
    T = len(r)
    tt = np.arange(T)
    for s in "LR":
        rows = [c for c in info["contacts"] if c["side"][0].upper() == s]
        if not rows:
            continue
        h = Hand(Human(), s, w["local"], w["world_transform"])
        j = h.arm + h.digits
        if key.startswith("open_the_microwave"):
            defect = np.maximum(0, depth[s] - 4.65)
            a = gaussian_filter1d(
                maximum_filter1d(np.minimum(1, defect * 2), size=15), 3
            )
        else:
            a = np.zeros(T)
            for c in rows:
                b, e = c["start"], c["end_exclusive"]
                a = np.maximum(a, ease((tt - b + 10) / 22) * ease((e - tt + 4) / 24))
        w["local"][:, j, :3, :3] = blend(w["local"][:, j, :3, :3], r[:, j, :3, :3], a)
        h = Hand(Human(), s, w["local"], w["world_transform"])
        report["hands"][s]["after"] = metrics(h, h.local, rows)
    np.savez_compressed(out / "worker.npz", **w)
    (out / "retarget.json").write_text(json.dumps(info))
    (out / "motion.json").write_text(json.dumps(report, indent=2))
    validate(key, out.name)
    inspect(key, out.name)
    windows(key, out.name)


if __name__ == "__main__":
    selective(sys.argv[1])
