"""Choose the least penetrating pose that preserves opposed contact on the real glass."""

import argparse
import shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from check_vessel import check
from quality import Human, read, write


def select(h, key, root):
    dest = root / "selected" / key
    dest.mkdir(exist_ok=True, parents=True)
    for f in ("source.json", "clearance.json"):
        shutil.copy2(root / "polished" / key / f, dest / f)
    d = dict(np.load(root / "polished" / key / "worker.npz"))
    a = np.load(root / "wrap" / key / "worker.npz")["local"]
    b = d["local"].copy()
    before = a[:, :, :3, :3].copy()
    after = b[:, :, :3, :3]
    changed = np.flatnonzero(np.max(abs(after - before), axis=(0, 2, 3)) > 1e-7)
    start = before[:, changed]
    rot = start.swapaxes(-1, -2) @ after[:, changed]
    rv = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_rotvec()
    shape = rot.shape
    results = []
    best = None
    for mix in (0.55, 0.72, 0.86, 1.0):
        d["local"][:, changed, :3, :3] = start @ Rotation.from_rotvec(
            rv * mix
        ).as_matrix().reshape(shape)
        np.savez_compressed(dest / "worker.npz", **d)
        check(h, key, root / "selected")
        metrics = read(dest / "skin-check.json")
        x = metrics["after"]
        score = 100 * max(0, 0.995 - x["opposed_fraction"]) + x["peak_inside_mm"]
        results.append(dict(mix=mix, **x))
        if best is None or score < best[0]:
            best = (score, metrics, d["local"].copy(), mix)
    d["local"] = best[2]
    np.savez_compressed(dest / "worker.npz", **d)
    write(dest / "skin-check.json", best[1])
    write(dest / "blend.json", {"mix": best[3], "observations": results})
    print("SELECTED", key, best[3], best[1]["after"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("key")
    a = p.parse_args()
    select(Human(), a.key, a.root)
