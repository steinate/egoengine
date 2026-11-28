"""Measure humeral twist relative to bind, using the actual shoulder–elbow bone axis."""

from pathlib import Path
import sys, numpy as np
from scipy.spatial.transform import Rotation
from joints import Rig, read, write


def humeral(h, l, s):
    j = h.idx(s + "_Upperarm")
    axis = h.rest[h.idx(s + "_Forearm"), :3, 3].copy()
    axis /= np.linalg.norm(axis)
    q = Rotation.from_matrix(h.rest[j, :3, :3].T @ l[:, j, :3, :3]).as_quat()
    twist = (np.rad2deg(2 * np.arctan2(q[:, :3] @ axis, q[:, 3])) + 180) % 360 - 180
    return twist


if __name__ == "__main__":
    run = Path(sys.argv[1])
    r = run / "a1-joint-replan"
    h = Rig(run)
    rows = {}
    for f in sorted((r / "final").glob("*/check.json")):
        ck = read(f)
        m = read(run / "a1-recorded-camera/tasks" / ck["key"] / "input.json")
        result = {}
        for name, dr in [("before", m["worker"]), ("after", f.with_name("worker.npz"))]:
            l = np.load(dr)["local"]
            result[name] = {}
            for s in "LR":
                v = humeral(h, l, s)
                result[name][s] = {
                    "peak_deg": round(float(abs(v).max()), 2),
                    "over_90_frames": int((abs(v) > 90).sum()),
                    "frame": int(abs(v).argmax()),
                }
        rows[ck["key"]] = result
    write(r / "humeral.json", rows)
    for name in ("before", "after"):
        peaks = np.array(
            [max(row[name][s]["peak_deg"] for s in "LR") for row in rows.values()]
        )
        print(name, np.percentile(peaks, [0, 50, 90, 100]), sum(peaks > 90))
