"""Fit native finger pads around a vessel while enforcing clearance through its full volume."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation
from torch.nn.functional import relu

from quality import (
    ArmSkin,
    Human,
    HERE,
    LAYOUT,
    RUN,
    read,
    write,
    tensor,
    table_distance,
    project_params,
)
from fit import object_data, events, interval
from solve_hoi import sdf


from vessel_geometry import Exterior, angles


def refit(h, key, out, iterations, spacing):
    src = RUN / "a1-recorded-camera/tasks" / key
    saved = out / "source.json"
    if not saved.exists():
        write(saved, read(src / "input.json"))
    m = read(saved)
    data = dict(np.load(m["worker"]))
    fit = read(LAYOUT / key / "fit.json")
    side = "L" if "_left_" in key else "R"
    wine = key.startswith("pour_redwine")
    name = "decanter" if wine else "watering_can"
    b, e = interval(next(v for v in events(fit, side) if v["object"] == name))
    shapes = object_data(key)
    shape = shapes[name]
    T = shape[-1]
    tn = T.cpu().numpy()
    n = len(T)
    ids = np.arange(0, n, 3)
    ids = np.unique(np.r_[ids, n - 1, b, e - 1])
    hold = (ids >= b) & (ids < e)
    a = ArmSkin(h, side, data["local"], data["world_transform"])
    wrist = a.ids[a.js[3]]
    q0 = a.params().cpu().numpy()
    prev, g = a.vertices(coef=a.coeff[:, :5])
    rel = ((prev - T[:, None, :3, 3]) @ T[:, :3, :3]).cpu().numpy()
    ext = None
    if wine:
        ext = Exterior(
            np.load(HERE / key / "objects" / name / "tri.npz")["tri"], tn[0, 2, :3]
        )
        target = ext.anchors(np.median(rel[b:e], axis=0))
    else:
        target = np.array(
            read(RUN / "a1-recorded-camera/watering/fits" / key / "fit-quality.json")[
                side
            ]["grasp_parts"][0]["points_object_m"]
        )
    digits = len(target)
    goal = tensor(target)
    w = np.clip((ids - b + 24) / 24, 0, 1) * np.clip((e + 8 - ids) / 8, 0, 1)
    w = tensor(w * w * (3 - 2 * w))
    knots = np.r_[[0] * 4, np.arange(spacing, n - 1, spacing), [n - 1] * 4]
    basis = BSpline(knots, np.eye(len(knots) - 4), 3)(np.arange(n))
    q0 = project_params(tensor(q0)).cpu().numpy()
    ctl = tensor(np.linalg.lstsq(basis, q0, rcond=None)[0])
    # Component caps are in the Worker's rest-pose YXZ wrist coordinates.
    cap = tensor(np.deg2rad([65, 19, 40]))

    def bound(q):
        q = project_params(q)
        return torch.cat(
            (q[:, :6], torch.maximum(-cap, torch.minimum(q[:, 6:9], cap)), q[:, 9:]), 1
        )

    ctl = bound(ctl).detach().requires_grad_()
    A = tensor(basis[ids])
    D = tensor(np.diff(ids))[:, None]
    Ti = T[ids]
    rot = Ti[:, :3, :3]
    old = g[ids, wrist]
    rests = tensor(q0[ids])
    others = [
        (a0, aa, bb, t[ids]) for obj, (a0, aa, bb, t) in shapes.items() if obj != name
    ]
    rng = np.random.default_rng(838)
    persistent = np.arange(5)

    def columns():
        return np.unique(
            np.r_[
                np.arange(5),
                rng.choice(np.arange(5, a.count), min(400, a.count - 5), False),
                rng.choice(
                    np.arange(a.count, len(a.dom)), min(80, len(a.dom) - a.count), False
                ),
                persistent,
            ]
        )

    def field(p, ind):
        if ext:
            return ext.distance((p - T[ind, None, :3, 3]) @ T[ind, :3, :3])
        return sdf(p, (*shape[:3], T[ind]))

    opt = torch.optim.Adam([ctl], lr=0.022)
    for it in range(iterations):
        if it % 45 == 0:
            with torch.no_grad():
                ix = ids[::4]
                v, _ = a.vertices(ix, q=tensor(basis[ix]) @ bound(ctl))
                clearance = field(v, ix)
                persistent = (
                    torch.topk(-clearance, 12, dim=1).indices.unique().cpu().numpy()
                )
            cols = columns()
            cf = a.coeff[:, cols].contiguous()
        if it in (int(iterations * 0.70), int(iterations * 0.9)):
            opt.param_groups[0]["lr"] *= 0.45
        q = A @ bound(ctl)
        v, g = a.vertices(ids, q, cf)
        local = (v - Ti[:, None, :3, 3]) @ rot
        err = (local[:, :digits] - goal).square().sum(-1)
        loss = 135 * ((err.mean(1) + 0.4 * err.max(1).values) * w).mean()
        delta = relu(0.0015 - field(v, ids))
        loss += 520 * delta.amax(1).square().mean() + 75 * delta.square().mean()
        loss += 140 * relu(0.005 - table_distance(v, fit)).amax(1).square().mean()
        for shape_other in others:
            loss += 150 * relu(0.003 - sdf(v, shape_other)).amax(1).square().mean()
        W = g[:, wrist]
        world = W[:, :3, :3]
        objrot = rot.transpose(1, 2) @ world
        loss += (
            (0.65 + 13 * (1 - w)) * (W[:, :3, 3] - old[:, :3, 3]).square().sum(1)
        ).mean()
        loss = loss.mean() + 0.00012 * (q - rests).square().mean()
        velocity = torch.diff(q, dim=0) / D
        loss += (
            0.9 * velocity.square().mean()
            + 2 * torch.diff(velocity, dim=0).square().mean()
        )
        for pose, limit, weight in [(world, 0.060, 1.0), (objrot, 0.022, 1.4)]:
            speed = (pose[1:] - pose[:-1]).square().sum((1, 2)).clamp_min(
                1e-12
            ).sqrt() / (2**0.5 * D[:, 0])
            weight_t = w[1:] * w[:-1] if pose is objrot else torch.ones_like(speed)
            loss += (
                weight * (relu(speed - limit).square() * weight_t).mean()
                + 0.018 * (speed.square() * weight_t).mean()
            )
        # At 30 Hz an isolated sequence can meet pointwise angle limits yet turn
        # almost halfway around. Bound displacement over an additional half second.
        span = np.searchsorted(ids, ids + 15)
        start = np.flatnonzero(span < len(ids))
        end = span[start]
        motion = (
            (world[end] - world[start]).square().sum((1, 2)).clamp_min(1e-12).sqrt()
        )
        loss += 0.42 * relu(motion - 1.12).square().mean()
        wrist_motion = (q[end, 6:9] - q[start, 6:9]).norm(dim=1)
        loss += 0.60 * relu(wrist_motion - 0.62).square().mean()
        rate = velocity[:, 6:9].norm(dim=1)
        loss += (
            4.0 * relu(rate - 0.042).square().mean()
            + 0.0012 * (q[:, 6:9] / cap).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            ctl.copy_(bound(ctl))
    final = tensor(basis) @ bound(ctl).detach()
    new = {**data, "local": data["local"].copy()}
    new["local"][:, a.js, :3, :3] = a.rotations(final).cpu().numpy()
    np.savez_compressed(out / "worker.npz", **new)
    report = {}
    for label, asset in [("before", data), ("after", new)]:
        arm = ArmSkin(h, side, asset["local"], asset["world_transform"])
        depth = []
        patch = []
        opposed = []
        glob = []
        clearance = []
        for ii in np.array_split(np.arange(n), 32):
            verts, G = arm.vertices(ii)
            loc = ((verts - T[ii, None, :3, 3]) @ T[ii, :3, :3]).cpu().numpy()
            dist = field(verts, ii).cpu().numpy()
            depth.extend(dist.min(1))
            glob.extend(G[:, wrist, :3, :3].cpu().numpy())
            clearance.extend(table_distance(verts, fit).amin(1).cpu().numpy())
            # Measure actual distal skin patches, including their azimuth, instead of tip anchors alone.
            ds = []
            for digit in range(digits):
                idx = np.flatnonzero(arm.dom == arm.js[6 + 3 * digit])
                p = loc[:, idx]
                dist_to_patch = np.linalg.norm(p - target[digit], axis=2)
                ds.append(np.min(dist_to_patch, axis=1))
            ds = np.stack(ds, axis=1)
            patch.extend(ds)
            opposed.extend((ds[:, 0] < 0.006) & (ds[:, 1:].min(1) < 0.006))
        R = asset["local"][:, arm.js[3], :3, :3]
        G = np.array(glob)
        depth = np.array(depth)
        ds = np.array(patch)[b:e]
        report[label] = {
            "max_inside_mm": float(max(0, -depth.min() * 1000)),
            "worst_depth_frame": int(depth.argmin()),
            "inside_gt3mm_frames": int((depth < -0.003).sum()),
            "max_local_step_deg": float(angles(R[:-1], R[1:]).max()),
            "max_world_step_deg": float(angles(G[:-1], G[1:]).max()),
            "max_local_half_second_deg": float(angles(R[:-15], R[15:]).max()),
            "max_world_half_second_deg": float(angles(G[:-15], G[15:]).max()),
            "opposed_patch_fraction_6mm": float(np.mean(opposed[b:e])),
            "median_digit_patch_mm": np.round(1000 * np.median(ds, axis=0), 2).tolist(),
            "table_min_mm": float(min(clearance) * 1000),
            "wrist_max_abs_deg": np.rad2deg(
                abs(arm.params().cpu().numpy()[:, 6:9]).max(0)
            )
            .round(2)
            .tolist(),
        }
    write(
        out / "review.json",
        {"task": key, "hold": [b, e], "target": target.tolist(), "metrics": report},
    )
    print(key, json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--iterations", type=int, default=390)
    p.add_argument("--spacing", type=int, default=9)
    args = p.parse_args()
    human = Human()
    for key in args.keys:
        refit(human, key, args.out / key, args.iterations, args.spacing)
