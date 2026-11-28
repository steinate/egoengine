"""Realize a tested wrist correction on the original two-bone Worker arm and wrist."""

from common import *
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator
from export_probe import export
from continuous import metrics


def unit(v):
    return v / np.maximum(np.linalg.norm(v), 1e-10)


def frame(x, z):
    x = unit(x)
    y = unit(np.cross(z, x))
    return np.column_stack((x, y, np.cross(x, y)))


def fit(task, choice):
    info, _, c, tri, T, aux = load(task)
    _, out = paths(task)
    base = HERE / task
    d = dict(np.load(base / "worker.npz"))
    orig = d["local"].copy()
    h = Human()
    h.world = d["world_transform"]
    arm = [
        h.idx(c["side"][0].upper() + "_" + s) for s in ["Upperarm", "Forearm", "Hand"]
    ]
    from pathlib import Path

    # Kept independent of the physics runtime that selected these four numbers.
    from scipy.interpolate import PchipInterpolator

    a, up, lateral, depth = choice
    b = c["start"]
    e = c["end_exclusive"]
    xp = [0, max(1, b - 58), b - 28, b - 10, b + 2, e - 1, min(len(T) + 40, e + 36)]
    vec = [
        [0, 0, 0],
        [0, 0, 0],
        [a, up, 0],
        [a * 0.65, up, 0],
        [lateral, depth, 0],
        [lateral, depth, 0],
        [0, 0, 0],
    ]
    correction = np.einsum(
        "tij,tj->ti",
        T[:, :3, :3],
        PchipInterpolator(xp, np.array(vec) / 1000)(np.arange(len(T))),
    )
    errors = []
    for i, pose in enumerate(d["local"]):
        G = h.fk(pose)
        s, el, w = G[arm, :3, 3]
        delta = correction[i]
        target = w + delta
        u = unit(target - s)
        l1 = np.linalg.norm(el - s)
        l2 = np.linalg.norm(w - el)
        dist = np.clip(np.linalg.norm(target - s), abs(l1 - l2) + 1e-5, l1 + l2 - 1e-5)
        neww = s + dist * u
        proj = (dist * dist + l1 * l1 - l2 * l2) / (2 * dist)
        pole = unit(el - s - u * ((el - s) @ u))
        newel = s + proj * u + np.sqrt(max(l1 * l1 - proj * proj, 0)) * pole
        n0 = unit(np.cross(el - s, w - el))
        n1 = unit(np.cross(newel - s, neww - newel))
        targets = [
            frame(newel - s, n1) @ frame(el - s, n0).T @ G[arm[0], :3, :3],
            frame(neww - newel, n1) @ frame(w - el, n0).T @ G[arm[1], :3, :3],
            G[arm[2], :3, :3],
        ]
        for j, r in zip(arm, targets):
            current = h.fk(pose)
            pose[j, :3, :3] = current[h.parents[j], :3, :3].T @ r
        errors.append(float(np.linalg.norm(h.fk(pose)[arm[-1], :3, 3] - target)))
    np.savez_compressed(out / "worker.npz", **d)
    (out / "retarget.json").write_text(json.dumps(info))
    report = json.load(open(base / "fit.json"))
    report["wrist_correction_mm"] = choice
    report["peak_wrist_realization_error_mm"] = round(max(errors) * 1000, 4)
    hh = Hand(h, c["side"][0].upper(), d["local"], d["world_transform"])
    report["after"] = metrics(hh, hh.local, [c])
    (out / "fit.json").write_text(json.dumps(report, indent=2))
    export(task)


if __name__ == "__main__":
    fit(sys.argv[1], list(map(float, sys.argv[2:])))
