"""Fit native hand motion over a fixed mechanism replay with explicit free-flight and contact phases."""

import json
import sys

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from scipy.interpolate import make_interp_spline

from solve_hoi import (
    HERE,
    MODES,
    Human,
    Hand,
    field,
    geometry,
    inputs,
    rotation,
    sdf,
    tensor,
    unit,
)
from track import loadcache
from worker_skin import load_skin

VERSION = "continuous"


def ease(x):
    x = np.clip(x, 0, 1)
    return x**3 * (10 - 15 * x + 6 * x * x)


def project_rotations(m):
    u, _, v = np.linalg.svd(m)
    u[..., :, -1] *= np.linalg.det(u @ v)[..., None]
    return u @ v


def transition(x0, x1, alpha, rotations):
    if rotations:
        a = Rotation.from_matrix(x0)
        d = (a.inv() * Rotation.from_matrix(x1)).as_rotvec()
        return np.stack([(a * Rotation.from_rotvec(d * t)).as_matrix() for t in alpha])
    return (1 - alpha[:, None, None]) * x0 + alpha[:, None, None] * x1


def plan(rest, segments, T, rotations=False):
    out = np.repeat(rest[None], T, axis=0)
    prior = rest
    prev = 0
    for i, (b, e, x) in enumerate(segments):
        if i == 0:
            dur = min(b, 72)
            if dur:
                out[b - dur : b] = transition(
                    prior, x[0], ease(np.arange(dur) / dur), rotations
                )
        elif b > prev:
            out[prev:b] = transition(
                prior, x[0], ease(np.arange(b - prev) / (b - prev)), rotations
            )
        out[b:e] = x
        prior = x[-1]
        prev = e
    if prev and prev < T:
        dur = min(65, T - prev)
        out[prev : prev + dur] = transition(
            prior, rest, ease(np.arange(dur) / dur), rotations
        )
        out[prev + dur :] = rest
    return out


def lip(tri, m, pads, q, model):
    import open3d as o3

    axis = unit(model["axis"])
    origin = model["origin"] * model["scale"]
    pts = tri.reshape(-1, 3) - origin
    radial = pts - (pts @ axis)[:, None] * axis
    far = np.linalg.norm(radial, axis=1)
    outward = unit(radial[far > np.quantile(far, 0.92)].mean(0))
    normal = unit(np.cross(axis, outward)) * np.sign(q[-1] - q[0])
    near = pads - origin
    lat = np.median(near @ axis)
    edge = float(np.max(pts[np.abs(pts @ axis - lat) < 0.09] @ outward))
    scene = o3.t.geometry.RaycastingScene()
    scene.add_triangles(
        np.asarray(tri.reshape(-1, 3), "f"),
        np.arange(tri.size // 3, dtype="uint32").reshape(-1, 3),
    )
    goals = []
    mid = []
    sgns = [1.0, -1.0, -1.0]
    for k, (away, dy) in enumerate(zip([0.006, 0.006, 0.008], [0.0, -0.006, 0.009])):
        beam = origin + outward * (edge - away) + axis * (lat + dy)
        intersections = []
        for s in [1.0, -1.0]:
            start = beam + normal * (s * 0.12)
            direction = -s * normal
            hit = float(
                scene.cast_rays(np.r_[start, direction][None].astype("f"))[
                    "t_hit"
                ].numpy()[0]
            )
            if not np.isfinite(hit):
                raise ValueError("Missing lid face at free-edge ray")
            intersections.append(start + direction * hit)
        mid.append(np.mean(intersections, axis=0))
        goals.append(intersections[0 if k == 0 else 1] + sgns[k] * normal * 0.0006)
    return np.array(goals), dict(
        origin=origin.tolist(),
        axis=axis.tolist(),
        outward=outward.tolist(),
        normal=normal.tolist(),
        edge=edge,
        mid=np.array(mid).tolist(),
        targets=np.array(goals).tolist(),
    )


def coordinates(hand, local):
    return hand.vertices(local)[:, hand.tips].detach().cpu().numpy()


def metrics(hand, local, rows):
    p = coordinates(hand, local)
    w = hand.h.idx(hand.side + "_Hand")
    rr = Rotation.from_matrix(local[:, w, :3, :3].detach().cpu().numpy())
    step = np.rad2deg((rr[:-1].inv() * rr[1:]).magnitude())
    a = np.linalg.norm(np.diff(p, axis=0, n=2), axis=2) * 1000
    start = min((r["start"] for r in rows), default=len(p) - 1)
    return dict(
        max_tip_step_mm=float(np.linalg.norm(np.diff(p, axis=0), axis=2).max() * 1000),
        tip_acc_p95_mm_frame2=float(np.quantile(a, 0.95)),
        peak_tip_acc_mm_frame2=float(a.max()),
        wrist_step_deg=float(step.max()),
        approach_tip_z_range_mm=float(np.ptp(p[: start + 1, 1, 2]) * 1000),
        approach_tip_path_mm=float(
            np.linalg.norm(np.diff(p[: start + 1, 1], axis=0), axis=1).sum() * 1000
        ),
    )


def run(key, version=VERSION):
    src, ep = inputs(key)
    chosen = json.loads((HERE / key / "choice.json").read_text())["variant"]
    old = HERE / (key + "-" + chosen)
    out = HERE / (key + "-" + version)
    out.mkdir(exist_ok=True)
    data = dict(np.load(old / "worker.npz"))
    info = json.loads((old / "retarget.json").read_text())
    T = len(data["local"])
    parts, table, raw = geometry(key)
    fields = []
    for n, (tri, mat) in parts.items():
        g, lo, hi = field(tri, HERE / key / (n + "-solid-sdf.npz"))
        fields.append((tensor(g)[None, None], tensor(lo), tensor(hi), tensor(mat)))
    result = {}
    laptop = None
    for side in ("L", "R"):
        h = Hand(Human(), side, data["local"], data["world_transform"])
        rows = sorted(
            [c for c in info["contacts"] if c["side"][0].upper() == side],
            key=lambda c: c["start"],
        )
        original = h.local.clone()
        before = metrics(h, original, rows)
        joints = h.arm + h.digits
        oldpad = coordinates(h, original)
        base = original.cpu().numpy()
        seg = []
        padseg = []
        active = np.zeros((T, 5))
        halfspace = None
        for c in rows:
            b, e = c["start"], c["end_exclusive"]
            digits = c["digits"]
            tri, m = parts[c["link"]]
            M = m[b:e]
            if key == "open_the_laptop" and version == "edgeaction":
                angle = np.rad2deg(np.load(src / "q-tracked.npy"))
                onset = int(np.flatnonzero(angle > np.median(angle[:b]) + 1.0)[0])
                c["source_gripper_start"] = b
                b = max(b, onset - 4)
                c["start"] = b
                M = m[b:e]
            rots = project_rotations(
                gaussian_filter1d(
                    base[b:e, joints, :3, :3], 3.3, axis=0, mode="nearest"
                )
            )
            canonical = (oldpad[b:e] - M[:, :3, 3][:, None]) @ M[:, :3, :3]
            # Stabilize contact in link coordinates; retain the free fingers' preshape.
            goals = gaussian_filter1d(canonical, 3, axis=0, mode="nearest")
            for j in digits:
                goals[:, j] = np.median(canonical[:, j], axis=0)
            if key == "open_the_laptop":
                q = np.load(src / "q-tracked.npy")
                model = loadcache(json.load(open(src / "tracking.json"))["cache"])
                tar, laptop = lip(
                    tri, m, np.median(canonical[:, digits], axis=0), q, model
                )
                goals[:, digits] = tar
                normal = np.array(laptop["normal"])
                outward = np.array(laptop["outward"])
                # First reach the space outside the free edge. Thumb stays on the opening side,
                # index/middle approach from underneath and curl inward before the lid lifts.
                npre = min(68 if version == "edgeaction" else 24, b)
                phase = np.arange(npre) / npre
                f = (
                    (0.2 * phase + 0.8 * ease((phase - 0.35) / 0.65))
                    if version == "edgeaction"
                    else ease(phase)
                )
                pre = goals[0].copy()
                pre[digits] += outward * 0.030
                pre[0] += normal * 0.014
                pre[1:3] -= normal * 0.009
                P = (
                    pre[None] * (1 - f[:, None, None])
                    + goals[0][None] * f[:, None, None]
                )
                W = m[b - npre : b]
                padseg.append(
                    (
                        b - npre,
                        b,
                        P @ W[:, :3, :3].transpose(0, 2, 1) + W[:, :3, 3][:, None],
                    )
                )
                seg.append((b - npre, b, np.repeat(rots[:1], npre, axis=0)))
                active[b - npre : b, digits] = 0.8
                halfspace = (
                    b,
                    e,
                    tensor(M[:, :3, :3] @ normal),
                    tensor(
                        goals[:, digits] @ M[:, :3, :3].transpose(0, 2, 1)
                        + M[:, :3, 3][:, None]
                    ),
                )
            seg.append((b, e, rots))
            padseg.append(
                (b, e, goals @ M[:, :3, :3].transpose(0, 2, 1) + M[:, :3, 3][:, None])
            )
            active[b:e, digits] = 1
        base = base.copy()
        base[:, joints, :3, :3] = plan(base[0, joints, :3, :3], seg, T, True)
        target = tensor(plan(oldpad[0], padseg, T))
        h.local = tensor(base)
        if not rows:
            new = h.local
            after = metrics(h, new, rows)
            data["local"] = new.cpu().numpy()
            result[side] = dict(before=before, after=after)
            continue
        # A cubic spline shared by adjacent frames limits how rapidly independent IK
        # corrections can change. Losses below also constrain the actual skinned motion.
        knots = np.unique(np.r_[np.arange(0, T, 5), T - 1])
        B = tensor(make_interp_spline(knots, np.eye(len(knots)), k=3)(np.arange(T)))
        v = torch.zeros((len(knots), len(joints), 3), device="cuda", requires_grad=True)
        opt = torch.optim.Adam([v], lr=0.025)
        limits = tensor(
            [
                [0.19, 0.16, 0.20],
                [0.85, 0.85, 0.85],
                [0.65, 0.07, 0.08],
                [0.72, 0.72, 0.72],
            ]
            + [[0.22, 0.13, 0.85]] * 15
        )
        active = tensor(active)
        skin = load_skin(h.h, side)
        dom = skin["ids"][np.arange(len(skin["weight"])), skin["weight"].argmax(1)]
        distal = [
            np.flatnonzero(dom == h.h.idx(side + "_" + name + "3"))
            for name in h.h.fingers[:3]
        ]
        for it in range(246):
            corr = (B @ v.flatten(1)).reshape(T, -1, 3).tanh() * limits
            loc = h.local.clone()
            rot = h.local[:, joints, :3, :3] @ rotation(corr)
            loc[:, joints, :3, :3] = rot
            p = h.vertices(loc)
            fingers = p[:, h.tips]
            err = ((fingers - target) * 100).square().sum(-1)
            contact = (err * active).sum() / active.sum().clamp_min(1)
            ds = torch.stack([sdf(p, g) for g in fields] + [p[:, :, 2] - table]).amin(0)
            collision = (torch.relu(0.001 - ds) * 100).square().amax(1)
            acc = (p[2:] - 2 * p[1:-1] + p[:-2]) * 100
            a = acc.square().sum(-1).amax(1)
            wr = rot[:, 3]
            wrist_speed = (wr[1:] - wr[:-1]).square().sum((-1, -2))
            vel = (fingers[1:] - fingers[:-1]).norm(dim=-1) * 100
            loss = (
                4 * contact
                + 0.32 * err.mean()
                + 7 * (collision.mean() + collision.topk(max(2, T // 20)).values.mean())
                + 5 * a.mean()
                + 6 * a.topk(max(2, T // 15)).values.mean()
                + 9 * torch.relu(vel - 2.1).square().mean()
                + 28
                * torch.relu(wrist_speed - 0.035).topk(max(2, T // 20)).values.mean()
                + 0.25 * corr.square().mean()
                + 0.2 * (v[1:] - v[:-1]).square().mean()
            )
            if halfspace is not None:
                b, e, n, g = halfspace
                # Keep the index and middle distal phalanges below the lid through loading.
                sidecost = []
                for j, s in enumerate([1, -1, -1]):
                    pts = p[b:e, distal[j]]
                    sep = ((pts - g[:, j, None]) * n[:, None]).sum(-1) * s
                    sidecost.append((torch.relu(-0.001 - sep) * 100).square().mean())
                loss += 4 * sum(sidecost)
            if it == 245:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it == 175:
                opt.param_groups[0]["lr"] = 0.009
        new = loc.detach()
        after = metrics(h, new, rows)
        data["local"] = new.cpu().numpy()
        result[side] = dict(before=before, after=after)
    for k in ["time", "source_frame", "world_transform", "ego", "front"]:
        assert np.array_equal(data[k], np.load(old / "worker.npz")[k])
    np.savez_compressed(out / "worker.npz", **data)
    (out / "retarget.json").write_text(json.dumps(info, indent=2))
    record = dict(task=key, previous=chosen, frames=T, hands=result, lip=laptop)
    (out / "motion.json").write_text(json.dumps(record, indent=2))
    print(key, result, flush=True)


if __name__ == "__main__":
    if "--edge" in sys.argv:
        run("open_the_laptop", "edgeaction")
    else:
        for task in (list(MODES) if sys.argv[1] == "all" else sys.argv[1:]):
            run(task)
