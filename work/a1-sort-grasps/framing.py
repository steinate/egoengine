"""Count frames in which even the recorded item's mesh projects fully outside the dataset camera."""

from extract_mesh import ROOT, REG, read, write
import numpy as np, sys


def framing(k):
    dr = ROOT / "final" / k
    z = np.load(REG / k / "views/tasks/extrinsics.npz")
    new = {}
    for e in read(dr / "recipe.json")["events"]:
        m = np.load(ROOT / "profiles" / k / (e["object"] + ".npz"))
        b = e["start"]
        end = e["end_exclusive"]
        T = z["T_camera_cv_from_world"][b:end] @ m["T"][b:end]
        K = z["K_fx_fy_cx_cy"][b:end]
        p = np.unique(m["tri"].reshape(-1, 3), axis=0)
        outside = 0
        partial = 0
        for j in range(len(T)):
            v = p @ T[j, :3, :3].T + T[j, :3, 3]
            uv = v[:, :2] / np.maximum(v[:, 2:], 0.0001) * K[j, :2] + K[j, 2:]
            # Conservative off-screen proof: the entire mesh lies beyond a single image edge.
            off = (
                (v[:, 2] <= 0).all()
                or (uv[:, 0] < 0).all()
                or (uv[:, 0] >= 640).all()
                or (uv[:, 1] < 0).all()
                or (uv[:, 1] >= 360).all()
            )
            outside += int(off)
            partial += int(
                not off
                and (
                    (uv[:, 0] < 0)
                    | (uv[:, 0] >= 640)
                    | (uv[:, 1] < 0)
                    | (uv[:, 1] >= 360)
                ).any()
            )
        new[e["object"]] = dict(
            held=end - b, fully_outside_frames=outside, partially_outside_frames=partial
        )
    write(dr / "recorded-framing.json", new)


if __name__ == "__main__":
    framing(sys.argv[1])
