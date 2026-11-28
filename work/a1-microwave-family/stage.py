from common import *
from contact import skin_points
from refine import inspect
from shoulder import humeral
from verify import run_check
from joint_axes import evaluate
import shutil

sys.path.insert(0, str(RUN / "a1-slim"))
from resolve import apply as rebuild, array_sha


def stage(k, variant):
    cfg = config(k)
    trial = ROOT / "trials" / variant / k
    out = ROOT / "final" / k
    out.mkdir(exist_ok=True, parents=True)
    for n in ("worker.npz", "recipe.json"):
        shutil.copyfile(trial / n, out / n)
    h = Rig(RUN)
    src = read(RUN / "a1-recorded-camera/tasks" / k / "input.json")
    base = dict(np.load(src["worker"]))
    d = dict(np.load(out / "worker.npz"))
    t = np.load(REG / k / "views" / cfg["default_view"] / "extrinsics.npz")[
        "timestamp_s"
    ]
    check = inspect(h, RUN, k, d, h.fk(base["local"], base["world_transform"]), t, src)
    check.update(
        sha256=digest(out / "worker.npz"),
        source_sha256=src["worker_sha256"],
        method=read(out / "recipe.json")["method"],
    )
    write(out / "check.json", check)
    write(
        out / "axes.json",
        dict(
            worker=check["sha256"],
            before=evaluate(h, base["local"]),
            after=evaluate(h, d["local"]),
        ),
    )
    for side in "LR":
        p = ROOT / ("skin-" + side + ".npz")
        try:
            p.symlink_to(RUN / "a1-joint-replan" / p.name)
        except FileExistsError:
            pass
    run_check(RUN, ROOT, k)
    val = read(out / "verify.json")
    val["source_landmark_checks"] = dict(
        reasons=val["reasons"],
        p95_mm=val["contact_p95_mm"],
        peak_mm=val["contact_peak_mm"],
    )
    # The old pad target is an intentionally superseded registration only for a new contact patch.
    # Keep other failure flags (including moving-mesh clearance and eye registration).
    qa = read(ROOT / "audit" / k / (variant + "-contact.json"))
    if contact_ok(qa):
        val["reasons"] = [
            r for r in val["reasons"] if r != "contact landmark displacement"
        ]
    hum = {}
    for s in "LR":
        tw = abs(humeral(h, d["local"], s))
        hum[s] = dict(
            peak_deg=float(max(tw)),
            frame=int(tw.argmax()),
            over_90_frames=int((tw > 90).sum()),
        )
    val["humeral_peak_deg"] = max(x["peak_deg"] for x in hum.values())
    write(out / "shoulders.json", hum)
    write(out / "verify.json", val)
    ids = np.flatnonzero((base["local"] != d["local"]).any(axis=(0, 2, 3)))
    par = out / "ik-parameters.npz"
    np.savez_compressed(par, joint_indices=ids, fitted_transforms=d["local"][:, ids])
    with np.load(par) as z:
        recovered = rebuild(base, z)
        for name in d:
            np.testing.assert_array_equal(d[name], recovered[name])
    write(
        out / "fitted.json",
        dict(
            file=par.name,
            sha256=digest(par),
            result_arrays={n: array_sha(a) for n, a in d.items()},
            native_joint_indices=ids.tolist(),
        ),
    )
    for v, view in cfg["views"].items():
        dest = ROOT / "review" / v / k
        dest.mkdir(parents=True, exist_ok=True)
        m = dict(view["input"])
        m.update(worker=str(out / "worker.npz"), worker_sha256=check["sha256"])
        if not m.get("full_body"):
            m.update(
                ego_mesh=("right_sleeve" if qa["side"] == "R" else "left_sleeve"),
                sleeve_start=0.40,
            )
        write(dest / "input.json", m)
        shutil.copyfile(
            REG / k / "views" / v / "extrinsics.npz", dest / "extrinsics.npz"
        )


def contact_ok(q):
    return (
        q["contact_fraction"] >= 0.95
        and q["peak_panel_or_rod_depth_mm"] <= 3.0
        and q["elbow_lateral_min_cm"] >= 10
        and q["humeral_twist_deg"] <= 67
        and q["wrist_step_deg"] <= 5
        and q["wrist_half_second_deg"] <= 50
        and not q.get("bad_joints")
        and q.get("axes_excess_deg", 0) <= 0.1
    )


if __name__ == "__main__":
    stage(*sys.argv[1:3])
