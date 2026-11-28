"""Keep original registered poses outside the intervals where contact needed correction."""

from pathlib import Path
import numpy as np, sys, hashlib
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from joints import Rig, read, write, exp, measure
from refine import inspect
from blend import coordinates
from polish import restore
from verify import run_check
from shoulder import humeral
from joint_axes import evaluate
from remedy_batch import promote


def correct(run, root, k):
    h = Rig(run)
    m = read(run / "a1-recorded-camera/tasks" / k / "input.json")
    dr = root / "final" / k
    prior = read(dr / "verify.json")
    if not prior["reasons"]:
        return
    base = dict(np.load(dr / "worker.npz"))
    old = base["local"]
    candidate = np.load(root / "special/final" / k / "worker.npz")["local"]
    orig = np.load(m["worker"])
    ref = h.fk(orig["local"], orig["world_transform"])
    t = np.load(run / "a1-recorded-camera/tasks" / k / "extrinsics.npz")["timestamp_s"]
    mask = {s: np.zeros(len(t)) for s in "LR"}
    for ev in prior["contacts"]:
        if ev["after_p95_mm"] > 9 or ev["gap_increase_p95_mm"] > 3.5:
            mask[ev["side"]][ev["begin"] : ev["end"]] = 1.0
    dest = root / "touch/final" / k
    dest.mkdir(parents=True, exist_ok=True)
    trs = {s: coordinates(h, old, candidate, s) for s in "LR"}
    for alpha in (0.48, 0.7, 0.30, 0.9, 0.18, 1.0):
        l = old.copy()
        for s in "LR":
            w = (
                alpha
                * gaussian_filter1d(
                    maximum_filter1d(mask[s], size=27), 5, mode="nearest"
                )[:, None]
            )
            for j, r, x, delta, seq in trs[s]:
                l[:, j, :3, :3] = r @ (
                    Rotation.from_euler(seq, x + w * delta).as_matrix()
                    if seq
                    else exp(w * delta)
                )
            sc, _ = measure(h, l, t)
            aa = evaluate(h, l)
            bad = {j for j, ss in enumerate(sc) if (ss > h.cap[j] + 0.05).any()}
            bad.update(h.idx(j) for j, v in aa.items() if v["max_excess_deg"] > 0.09)
            if abs(humeral(h, l, s)).max() > 89.85:
                bad.add(h.idx(s + "_Upperarm"))
            restore(h, l, s, bad)
        d = {**base, "local": l}
        ck = inspect(h, run, k, d, ref, t, m)
        np.savez_compressed(dest / "worker.npz", **d)
        ck.update(
            method="contact-window bounded native correction",
            source_sha256=m["worker_sha256"],
            sha256=hashlib.sha256((dest / "worker.npz").read_bytes()).hexdigest(),
        )
        write(dest / "check.json", ck)
        run_check(run, root / "touch", k)
        qa = read(dest / "verify.json")
        if max(abs(humeral(h, l, s)).max() for s in "LR") > 90.02:
            qa["reasons"].append("humeral twist")
        if max(v["max_excess_deg"] for v in evaluate(h, l).values()) > 0.10:
            qa["reasons"].append("native component limits")
        write(dest / "verify.json", qa)
        if not qa["reasons"]:
            promote(dest, dr)
            print("ACCEPT", k, alpha, flush=True)
            return


if __name__ == "__main__":
    run = Path(sys.argv[1])
    root = run / "a1-joint-replan"
    for k in sys.argv[2:]:
        correct(run, root, k)
