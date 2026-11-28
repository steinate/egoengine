"""Audit actual native vertices against exact local rays through the animated lid."""

import json
import numpy as np
from thumb_lift import OLD, OUT, setup, KEY
from continuous import Hand, Human, metrics, inputs
from validate import validate
from interaction import inspect
from windows import windows


def check(folder):
    _, info, parts, table, _, dom, lid = setup()
    w = np.load(folder / "worker.npz")
    h = Hand(Human(), "R", w["local"], w["world_transform"], dense=True)
    T = len(w["time"])
    ids = np.arange(T)
    inside = []
    close = []
    thumb_under = []
    index_over = []
    inset = []
    full_index = []
    for a in range(0, T, 12):
        f = ids[a : a + 12]
        p = lid.local(h.vertices(h.local[f]), f)
        _, _, edge = lid.surfaces(p)
        xyz = p.cpu().numpy()
        dist = edge.cpu().numpy()

        def hit(s):
            start = xyz.copy()
            start[..., 2] = s * 0.15
            dr = np.zeros_like(start)
            dr[..., 2] = -s
            t = lid.ray.cast_rays(np.concatenate([start, dr], axis=-1).astype("f"))[
                "t_hit"
            ].numpy()
            return s * (0.15 - t)

        low, high = hit(-1), hit(1)
        penetration = (xyz[..., 2] > low) & (xyz[..., 2] < high) & (dist < 0)
        for i in range(len(f)):
            points = xyz[i, penetration[i]]
            inside.append(
                1000 * float(lid.ray.compute_distance(points).numpy().max())
                if len(points)
                else 0.0
            )
        both = []
        for j in range(2):
            g = dom == h.digits[j * 3 + 2]
            rel = low[:, g] - xyz[:, g, 2] if j == 0 else xyz[:, g, 2] - high[:, g]
            # Signed normal gap is computed at the SAME lateral and radial coordinate.
            # Reject exterior-side points, and points too close to the side wall to support a lift.
            valid = (dist[:, g] < -0.002) & (rel >= -0.00035) & np.isfinite(rel)
            best = np.where(valid, np.abs(rel), np.inf).min(1)
            pick = np.where(valid, np.abs(rel), np.inf).argmin(1)
            both.append(best * 1000)
            if not j:
                thumb_under.extend(best * 1000)
                inset.extend(-1000 * dist[:, g][np.arange(len(f)), pick])
            else:
                index_over.extend(best * 1000)
        close.extend(np.max(both, axis=0))
    q = np.rad2deg(np.load(inputs(KEY)[0] / "q-tracked.npy"))
    rise = int(np.flatnonzero(q > np.median(q[:100]) + 1)[0])
    span = slice(rise, None)
    valid = np.array(close) < 3
    onset = next((i for i in range(T - 4) if valid[i : i + 5].all()), None)

    def bounded(v):
        return [round(float(x), 3) if np.isfinite(x) else None for x in v]

    summary = dict(
        first_one_degree_open_frame=rise,
        first_sustained_opposed_edge_frame=onset,
        opposed_hold_pct=round(100 * float(valid[span].mean()), 2),
        p95_thumb_under_gap_mm=bounded([np.quantile(thumb_under[span], 0.95)])[0],
        p95_index_top_gap_mm=bounded([np.quantile(index_over[span], 0.95)])[0],
        median_thumb_inset_mm=round(float(np.median(inset[span])), 2),
        max_lid_penetration_mm=round(max(inside), 3),
        max_lid_penetration_frame=int(np.argmax(inside)),
        max_lid_penetration_during_lift_mm=round(max(inside[span]), 3),
        screenshot_frame=229,
        screenshot_penetration_mm=round(inside[229], 3),
        screenshot_thumb_under_gap_mm=bounded([thumb_under[229]])[0],
        screenshot_index_top_gap_mm=bounded([index_over[229]])[0],
        lift_frames=len(q) - rise,
        motion=metrics(h, h.local, info["contacts"]),
    )
    return summary


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        OUT = OUT.parent / (KEY + "-" + sys.argv[1])
    summary = {p.name: check(p) for p in (OLD, OUT)}
    (OUT / "thumb-audit.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)
    validate(KEY, OUT.name)
    inspect(KEY, OUT.name)
    windows(KEY, OUT.name)
