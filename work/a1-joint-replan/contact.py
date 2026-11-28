from pathlib import Path
import numpy as np
from joints import read


def phases(m, side, n):
    dirs = [Path(m["worker"]).parent, Path(m["original"])]
    if m.get("layout"):
        dirs.insert(
            0, Path(read(Path(m["layout"]) / "fit.json")["source_worker"]).parent
        )
    mask = np.zeros((n, 5), bool)
    for dr in dirs:
        f = dr / "retarget.json"
        if not f.exists():
            continue
        ev = read(f).get("contacts")
        if not ev:
            continue
        if isinstance(ev, dict):
            ev = [dict(v, side=k) for k, g in ev.items() for v in g]
        for event in ev:
            if event["side"][0].upper() != side:
                continue
            b = int(event.get("begin", event.get("start", 0)))
            e = int(event.get("end", event.get("end_exclusive", n)))
            digits = event.get("digits", list(range(5)))
            mask[max(0, b) : min(n, e), digits] = True
        return mask
    raise ValueError("Missing contact records for " + m["key"])


def skin_points(run, side, globals_, indices=slice(0, 5)):
    with np.load(run / "a1-joint-replan" / ("skin-" + side + ".npz")) as mesh:
        ids = mesh["ids"][indices]
        wt = mesh["weight"][indices]
        offset = mesh["offset"][indices]
    g = globals_[:, ids]
    return (
        (g[:, :, :, :3, :3] @ offset[None, :, :, :, None])[..., 0]
        * wt[None, :, :, None]
        + g[:, :, :, :3, 3] * wt[None, :, :, None]
    ).sum(2)
