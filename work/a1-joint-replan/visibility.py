"""Project the actual contact pads into each pre-existing, calibrated view."""

from pathlib import Path
import sys, numpy as np
from joints import Rig, read, write
from contact import skin_points
from verify import windows


def run_all(run):
    root = run / "a1-joint-replan"
    camera = run / "a1-recorded-camera"
    views = read(camera / "body-view.json")
    h = Rig(run)
    rows = {}
    for k, layout in sorted(views.items()):
        dr = root / "final" / k
        d = np.load(dr / "worker.npz")
        m = read(camera / "tasks" / k / "input.json")
        g = h.fk(d["local"], d["world_transform"])
        events = windows(m)
        ps = {s: skin_points(run, s, g) for s in "LR"}
        groups = ["aligned" if layout["full_body"] else "tasks"]
        if layout["full_body"] or layout.get("eye_alternate"):
            groups += ["eyes"]
        if layout.get("eye_alternate"):
            groups += ["overview"]
        rows[k] = {}
        for view in groups:
            z = np.load(camera / view / k / "extrinsics.npz")
            q = z["T_camera_cv_from_world"]
            K = z["K_fx_fy_cx_cy"]
            vals = []
            for ev in events:
                s = ev["side"][0].upper()
                b = ev.get("begin", ev.get("start", 0))
                e = ev.get("end", ev.get("end_exclusive", len(g)))
                p = ps[s][b:e, ev.get("digits", list(range(5)))]
                cv = p @ q[b:e, :3, :3].swapaxes(1, 2) + q[b:e, None, :3, 3]
                dep = cv[:, :, 2]
                uv = (
                    cv[:, :, :2]
                    / np.maximum(dep[:, :, None], 0.0001)
                    * K[b:e, None, :2]
                    + K[b:e, None, 2:]
                )
                inside = (
                    (dep > 0.015)
                    & (uv[:, :, 0] >= 1)
                    & (uv[:, :, 0] < 639)
                    & (uv[:, :, 1] >= 1)
                    & (uv[:, :, 1] < 359)
                )
                vals.append(
                    dict(
                        start=int(b),
                        end=int(e),
                        side=s,
                        fraction=float(inside.any(1).mean()),
                    )
                )
            rows[k][view] = vals
    write(root / "visibility.json", rows)
    for k, options in rows.items():
        best = max(min(x["fraction"] for x in v) for v in options.values())
        if best < 0.7:
            print(k, round(best, 2), flush=True)


if __name__ == "__main__":
    run_all(Path(sys.argv[1]))
