"""Alternate whole-hand slew projection with local native wrist and shoulder limits."""

from pathlib import Path
import sys, numpy as np, hashlib, time
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from joints import Rig, read, write, geo, exp, logrot, measure
from replan import euler, axis, D, temporal
from vessel import project
from polish import restore
from refine import inspect
from verify import run_check
from remedy_batch import promote
from shoulder import humeral
from joint_axes import evaluate


def settle(run, root, key, input_phase="polished", output_phase="settled"):
    src = root / input_phase / "final" / key
    qa = read(src / "verify.json")
    if "world wrist motion" not in qa["reasons"]:
        return
    m = read(run / "a1-recorded-camera/tasks" / key / "input.json")
    prior = dict(np.load(m["worker"]))
    d = dict(np.load(src / "worker.npz"))
    h = Rig(run)
    l = d["local"]
    w = d["world_transform"]
    t = np.load(run / "a1-recorded-camera/tasks" / key / "extrinsics.npz")[
        "timestamp_s"
    ]
    for side in "LR":
        j = h.idx(side + "_Hand")
        affected = [
            h.idx(side + "_" + s) for s in ("Clavicle", "Upperarm", "Forearm", "Hand")
        ]
        for it in range(15):
            g = h.fk(l, w)
            R = g[:, j, :3, :3]
            bad = np.zeros(len(l), bool)
            for lag, cap in [(1, 7), (15, 72)]:
                err = geo(R[lag:] @ R[:-lag].swapaxes(1, 2))
                ids = np.where(err > cap - 0.015)[0]
                for k in range(lag + 1):
                    bad[ids + k] = True
            if not bad.any():
                break
            target = project(R, np.eye(3), [180, 6.78, 69.5])
            l[:, j, :3, :3] = g[:, h.parents[j], :3, :3].swapaxes(1, 2) @ target
            restore(h, l, side, {j})
            if it in (2, 5, 8, 11, 14):
                mask = gaussian_filter1d(
                    maximum_filter1d(bad.astype(float), size=9), 2
                )[:, None]
                for k in affected[:-1]:
                    rel = h.rest[k, :3, :3].T @ l[:, k, :3, :3]
                    v = logrot(rel)
                    v += (
                        gaussian_filter1d(v, 2 + it / 3, axis=0, mode="nearest") - v
                    ) * mask
                    l[:, k, :3, :3] = h.rest[k, :3, :3] @ exp(v)
                restore(h, l, side, set(affected))
    dst = root / output_phase / "final" / key
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / "worker.npz", **d)
    ref = h.fk(prior["local"], prior["world_transform"])
    ck = inspect(h, run, key, d, ref, t, m)
    ck.update(
        method="native upper-arm and whole-hand velocity projection",
        source_sha256=m["worker_sha256"],
        sha256=hashlib.sha256((dst / "worker.npz").read_bytes()).hexdigest(),
    )
    write(dst / "check.json", ck)
    run_check(run, root / output_phase, key)
    qq = read(dst / "verify.json")
    qq["humeral_peak_deg"] = max(abs(humeral(h, l, s)).max() for s in "LR")
    if qq["humeral_peak_deg"] > 90.02:
        qq["reasons"].append("humeral twist")
    if max(v["max_excess_deg"] for v in evaluate(h, l).values()) > 0.10:
        qq["reasons"].append("native component limits")
    if key.startswith("pour_redwine_"):
        from check_vessel import check
        from quality import Human

        write(dst / "source.json", m)
        check(Human(), key, dst.parent)
        cc = read(dst / "skin-check.json")["after"]
        if cc["peak_inside_mm"] > 3 or cc["opposed_fraction"] < 0.97:
            qq["reasons"].append("exterior neck contact")
    write(dst / "verify.json", qq)
    if (
        input_phase == "polished"
        and ck["limits_ok"]
        and "world wrist motion" not in qq["reasons"]
        and qq["humeral_peak_deg"] <= 90.02
    ):
        promote(dst, root / "final" / key)
    print(key, qq["reasons"], flush=True)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    root = run / "a1-joint-replan"
    sys.path.insert(0, str(run / "a1-hoi-quality"))
    stats = read(root / "humeral.json")
    keys = [
        k
        for k, row in stats.items()
        if max(v["peak_deg"] for v in row["after"].values()) > 90
    ]
    while keys:
        for k in keys.copy():
            if not (root / "polished/final" / k / "verify.json").exists():
                continue
            try:
                settle(run, root, k)
            except Exception:
                import traceback

                traceback.print_exc()
            keys.remove(k)
        if keys:
            time.sleep(8)
