"""Choose the smallest verified wrist correction that keeps the glass clear."""

from pathlib import Path
import sys, numpy as np, hashlib
from scipy.spatial.transform import Rotation
from joints import Rig, read, write, exp, measure
from blend import coordinates
from polish import restore
from refine import inspect
from verify import run_check
from remedy_batch import promote
from joint_axes import evaluate
from shoulder import humeral


def select(run):
    from check_vessel import check
    from quality import Human

    h = Human()
    rig = Rig(run)
    r = run / "a1-joint-replan"
    k = "pour_redwine_right_arm"
    ori = read(run / "a1-recorded-camera/tasks" / k / "input.json")
    raw = np.load(ori["worker"])
    ref = rig.fk(raw["local"], raw["world_transform"])
    t = np.load(run / "a1-recorded-camera/tasks" / k / "extrinsics.npz")["timestamp_s"]
    dr = r / "final" / k
    inc = read(dr / "skin-check.json")["after"]
    a = dict(np.load(r / "glass/final" / k / "worker.npz"))
    b = np.load(r / "clear/final" / k / "worker.npz")["local"]
    trs = coordinates(rig, a["local"], b, "R")
    dst = r / "light/final" / k
    dst.mkdir(parents=True, exist_ok=True)
    write(dst / "source.json", ori)
    for alpha in (0.48, 0.6, 0.72, 0.82):
        l = a["local"].copy()
        for j, R, u, v, seq in trs:
            l[:, j, :3, :3] = R @ (
                Rotation.from_euler(seq, u + v * alpha).as_matrix()
                if seq
                else exp(v * alpha)
            )
        ax = evaluate(rig, l)
        restore(
            rig,
            l,
            "R",
            {rig.idx(j) for j, v in ax.items() if v["max_excess_deg"] > 0.09},
        )
        d = {**a, "local": l}
        ck = inspect(rig, run, k, d, ref, t, ori)
        if (
            not ck["limits_ok"]
            or max(abs(humeral(rig, l, s)).max() for s in "LR") > 90.02
        ):
            continue
        np.savez_compressed(dst / "worker.npz", **d)
        ck.update(
            method="minimal localized exterior correction on bounded Worker skeleton",
            source_sha256=ori["worker_sha256"],
            sha256=hashlib.sha256((dst / "worker.npz").read_bytes()).hexdigest(),
        )
        write(dst / "check.json", ck)
        run_check(run, r / "light", k)
        if read(dst / "verify.json")["reasons"]:
            continue
        check(h, k, dst.parent)
        v = read(dst / "skin-check.json")["after"]
        if (
            v["peak_inside_mm"] <= 2.85
            and v["opposed_skin_frames"] > inc["opposed_skin_frames"]
        ):
            promote(dst, dr)
            print("ACCEPT", alpha, v)
            break


if __name__ == "__main__":
    p = Path(sys.argv[1])
    sys.path.insert(0, str(p / "a1-hoi-quality"))
    select(p)
