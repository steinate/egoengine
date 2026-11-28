"""Keep verified grasp articulation while replacing older free-flight movement, or repair clearance."""

import json
import sys
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import make_interp_spline
from scipy.spatial.transform import Rotation
from continuous import (
    HERE,
    Hand,
    Human,
    VERSION,
    geometry,
    metrics,
    plan,
    ease,
    project_rotations,
    rotation,
    sdf,
    tensor,
    field,
)
from validate import validate
from interaction import inspect
from windows import windows


def blend(a, b, w):
    shape = a.shape
    x = Rotation.from_matrix(a.reshape(-1, 3, 3))
    y = Rotation.from_matrix(b.reshape(-1, 3, 3))
    t = np.repeat(w, a.shape[1])[:, None]
    return (
        (x * Rotation.from_rotvec((x.inv() * y).as_rotvec() * t))
        .as_matrix()
        .reshape(shape)
    )


def refine(key, mode="grip"):
    src = HERE / (key + "-" + VERSION)
    out = HERE / (key + "-clear-motion")
    out.mkdir(exist_ok=True)
    record = json.load(open(src / "motion.json"))
    info = json.load(open(src / "retarget.json"))
    old = HERE / (key + "-" + record["previous"])
    olddata = dict(np.load(old / "worker.npz"))
    w = dict(np.load(src / "worker.npz"))
    T = len(w["time"])
    parts, table, _ = geometry(key)
    fields = []
    for n, (tri, mat) in parts.items():
        g, lo, hi = field(tri, HERE / key / (n + "-solid-sdf.npz"))
        fields.append((tensor(g)[None, None], tensor(lo), tensor(hi), tensor(mat)))
    for side in ("L", "R"):
        rows = [c for c in info["contacts"] if c["side"][0].upper() == side]
        if not rows:
            continue
        h = Hand(Human(), side, w["local"], w["world_transform"], dense=True)
        js = h.arm + h.digits
        # Native twist helpers also follow the same flight/contact timing as their parent arm.
        twist = [
            i
            for i, n in enumerate(h.h.short)
            if n.startswith(side + "_") and "Twist" in n and ("arm" in n or "Arm" in n)
        ]
        prior = olddata["local"]
        base = w["local"].copy()
        if twist:
            sub = [
                (
                    r["start"],
                    r["end_exclusive"],
                    project_rotations(
                        gaussian_filter1d(
                            prior[r["start"] : r["end_exclusive"], twist, :3, :3],
                            2,
                            axis=0,
                            mode="nearest",
                        )
                    ),
                )
                for r in rows
            ]
            base[:, twist, :3, :3] = plan(prior[0, twist, :3, :3], sub, T, True)
        if mode == "grip":
            for r in rows:
                b, e = r["start"], r["end_exclusive"]
                rot = project_rotations(
                    gaussian_filter1d(
                        prior[b:e, js, :3, :3], 1.25, axis=0, mode="nearest"
                    )
                )
                lo = max(0, b - 16)
                hi = min(T, e + 17)
                idx = np.clip(np.arange(lo, hi) - b, 0, e - b - 1)
                weights = ease((np.arange(lo, hi) - lo) / max(1, b - lo))
                if e < T:
                    weights *= ease((hi - 1 - np.arange(lo, hi)) / max(1, hi - e))
                base[lo:hi, js, :3, :3] = blend(
                    base[lo:hi, js, :3, :3], rot[idx], weights
                )
        h.local = tensor(base)
        full = (h.ids, h.offset, h.weights)

        def select(ids):
            h.ids, h.offset, h.weights = [a[ids] for a in full]

        def clear(p, a, b):
            return torch.stack(
                [sdf(p, (g, l, u, m[a:b])) for g, l, u, m in fields]
                + [p[:, :, 2] - table]
            ).amin(0)

        if mode == "collision":
            knots = np.unique(np.r_[np.arange(0, T, 4), T - 1])
            B = tensor(make_interp_spline(knots, np.eye(len(knots)), k=3)(np.arange(T)))
            v = torch.zeros((len(knots), len(js), 3), device="cuda", requires_grad=True)
            opt = torch.optim.Adam([v], lr=0.015)
            scale = tensor(
                [
                    [0.12, 0.12, 0.15],
                    [0.35, 0.35, 0.35],
                    [0.35, 0.035, 0.035],
                    [0.35, 0.38, 0.30],
                ]
                + [[0.16, 0.08, 0.38]] * 15
            )

            def pose():
                corr = (B @ v.flatten(1)).reshape(T, -1, 3).tanh() * scale
                loc = h.local.clone()
                loc[:, js, :3, :3] = h.local[:, js, :3, :3] @ rotation(corr)
                return loc

            select(h.tips)
            reference = h.vertices(h.local).detach()
            for repeat in range(3):
                h.ids, h.offset, h.weights = full
                selected = set(h.tips.tolist())
                with torch.no_grad():
                    loc = pose()
                    for a in range(0, T, 20):
                        b = min(T, a + 20)
                        d = clear(h.vertices(loc[a:b]), a, b)
                        val, ix = d.topk(10, dim=1, largest=False)
                        selected.update(ix[val < 0.004].cpu().tolist())
                ids = list(h.tips) + sorted(selected - set(h.tips))
                select(ids)
                for it in range(80):
                    x = h.vertices(pose())
                    d = clear(x, 0, T)
                    pen = (torch.relu(-0.001 - d) * 100).square().amax(1)
                    delta = ((x[:, :5] - reference) * 100).square().sum(-1)
                    acc = (x[2:] - 2 * x[1:-1] + x[:-2]) * 100
                    jerk = acc.square().sum(-1).amax(1)
                    loss = (
                        16 * pen.mean()
                        + 32 * pen.topk(max(1, T // 35)).values.mean()
                        + 2.2 * delta.mean()
                        + 0.3 * delta.amax(1).mean()
                        + 3 * jerk.mean()
                        + 7 * jerk.topk(max(2, T // 15)).values.mean()
                        + 0.25 * v.square().mean()
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            base = pose().detach().cpu().numpy()
        h.ids, h.offset, h.weights = full
        w["local"] = base
        # Use the original, identically sampled audit hand for comparison.
        audit = Hand(Human(), side, base, w["world_transform"])
        record["hands"][side]["after"] = metrics(audit, audit.local, rows)
    np.savez_compressed(out / "worker.npz", **w)
    (out / "retarget.json").write_text(json.dumps(info, indent=2))
    (out / "motion.json").write_text(json.dumps(record, indent=2))
    validate(key, out.name)
    inspect(key, out.name)
    windows(key, out.name)


if __name__ == "__main__":
    refine(*sys.argv[1:])
