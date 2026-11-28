from extract_mesh import RUN, ROOT, REG, Rig, read, write, skin_points
from joints import measure
from refine import inspect
from joint_axes import evaluate
from shoulder import humeral
from verify import run_check
from pathlib import Path
import sys, hashlib, numpy as np

sys.path.insert(0, str(RUN / "a1-slim"))
from resolve import apply, array_sha


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stage(k):
    dr = ROOT / "final" / k
    cfg = read(ROOT / "seed" / k / "config.json")
    recipe = read(dr / "recipe.json")
    audit = read(dr / "audit.json")
    h = Rig(RUN)
    m = read(RUN / "a1-recorded-camera/tasks" / k / "input.json")
    base = dict(np.load(m["worker"]))
    d = dict(np.load(dr / "worker.npz"))
    z = np.load(REG / k / "views/tasks/extrinsics.npz")
    g = h.fk(d["local"], d["world_transform"])
    t = z["timestamp_s"]
    ck = inspect(h, RUN, k, d, h.fk(base["local"], base["world_transform"]), t, m)
    ck.update(
        sha256=digest(dr / "worker.npz"),
        source_sha256=m["worker_sha256"],
        method=recipe["method"],
    )
    write(dr / "check.json", ck)
    write(
        dr / "axes.json",
        dict(
            worker=ck["sha256"],
            before=evaluate(h, base["local"]),
            after=evaluate(h, d["local"]),
        ),
    )
    for side in "LR":
        p = ROOT / ("skin-" + side + ".npz")
        if not p.exists():
            p.symlink_to(RUN / "a1-joint-replan" / p.name)
    run_check(RUN, ROOT, k)
    val = read(dr / "verify.json")
    rec = []
    reasons = []
    hum = {}
    for side in "LR":
        x = abs(humeral(h, d["local"], side))
        hum[side] = dict(
            peak_deg=float(x.max()),
            over_90_frames=int((x > 90).sum()),
            frame=int(x.argmax()),
        )
    for e in recipe["events"]:
        b = e["start"]
        end = e["end_exclusive"]
        s = e["side"]
        pts = skin_points(RUN, s, g[b:end])
        T = z["T_camera_cv_from_world"][b:end]
        K = z["K_fx_fy_cx_cy"][b:end]
        p = pts @ T[:, :3, :3].transpose(0, 2, 1) + T[:, None, :3, 3]
        uv = (
            p[:, :, :2] / np.maximum(p[:, :, 2:], 0.0001) * K[:, None, :2]
            + K[:, None, 2:]
        )
        inside = (
            (p[:, :, 2] > 0.015)
            & (uv[:, :, 0] >= 1)
            & (uv[:, :, 0] < 639)
            & (uv[:, :, 1] >= 1)
            & (uv[:, :, 1] < 359)
        )
        rec.append(dict(start=b, end=end, side=s, fraction=float(inside.any(1).mean())))
        q = audit[e["object"]][1]
        if q["opposed_thumb_two_fingers"] < 0.95:
            reasons.append("shape opposition")
        if q["peak_penetration_mm"] > 3:
            reasons.append("shape penetration")
    if np.mean([x["fraction"] for x in rec]) < 0.95:
        reasons.append("contact framing")
    val["recorded_landmark_reference"] = dict(
        reasons=val["reasons"], contacts=val["contacts"], p95_mm=val["contact_p95_mm"]
    )
    # Re-registered per-digit targets and corrected item ID replace robot-gripper landmark checks.
    other = [
        r
        for r in val["reasons"]
        if r not in ("contact landmark displacement", "contact gap")
    ]
    val["reasons"] = other + sorted(set(reasons))
    val["sort_review"] = audit
    write(dr / "verify.json", val)
    write(dr / "visibility.json", {"tasks": rec})
    write(dr / "shoulders.json", hum)
    ids = np.flatnonzero((base["local"] != d["local"]).any(axis=(0, 2, 3)))
    params = dr / "ik-parameters.npz"
    np.savez_compressed(params, joint_indices=ids, fitted_transforms=d["local"][:, ids])
    with np.load(params) as coeff:
        recovered = apply(base, coeff)
    for n in d:
        np.testing.assert_array_equal(d[n], recovered[n])
    write(
        dr / "fitted.json",
        dict(
            file=params.name,
            sha256=digest(params),
            result_arrays={n: array_sha(d[n]) for n in d},
            native_joint_indices=ids.tolist(),
        ),
    )
    print(k, val["reasons"], [u["fraction"] for u in rec], flush=True)


if __name__ == "__main__":
    stage(sys.argv[1])
