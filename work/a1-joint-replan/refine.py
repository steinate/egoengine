"""Contact-constrained, continuous native arm and finger IK on the registered episode."""

import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np
from scipy.interpolate import BSpline
import torch
from torch.nn.functional import relu
from joints import Rig, read, write, measure, geo
from contact import phases, skin_points
from replan import euler, temporal, axis, exp, limit_vector, D


def source_fields(run, key, m):
    from fit import object_data

    if not (run / "a1-hoi-quality" / key / "objects").exists():
        return {}, None
    fit = read(Path(m["layout"]) / "fit.json") if m.get("layout") else None
    return object_data(key), fit


def score(x):
    return (
        x["hold_p95_mm"]
        + 0.32 * x["hold_max_mm"]
        + 0.035 * x["p95_mm"]
        + 0.01 * x["max_mm"]
    )


def inspect(h, run, key, d, base, t, m):
    l = d["local"]
    g = h.fk(l, d["world_transform"])
    metrics, frames = measure(h, l, t)
    result = {}
    for side in "LR":
        dist = (
            np.linalg.norm(
                skin_points(run, side, g) - skin_points(run, side, base), axis=2
            )
            * 1000
        )
        mask = phases(m, side, len(l))
        held = dist[mask]
        result[side] = dict(
            p95_mm=float(np.percentile(dist, 95)),
            max_mm=float(dist.max()),
            hold_p95_mm=float(np.percentile(held, 95)) if len(held) else 0.0,
            hold_max_mm=float(held.max()) if len(held) else 0.0,
            contact_frames=int(mask.any(1).sum()),
        )
    return dict(
        key=key,
        frames=len(t),
        landmarks=result,
        scores=metrics.round(3).tolist(),
        worst_frames=frames.tolist(),
        limits_ok=bool((metrics <= h.cap + 0.085).all()),
    )


def refine(h, rig, run, root, key, iterations, retry=False, surface=False):
    from quality import ArmSkin, tensor, table_distance, project_params
    from solve_hoi import rotation, sdf

    src = read(run / "a1-recorded-camera/tasks" / key / "input.json")
    d = dict(np.load(src["worker"]))
    old = d["local"]
    world = d["world_transform"]
    n = len(old)
    t = np.load(run / "a1-recorded-camera/tasks" / key / "extrinsics.npz")[
        "timestamp_s"
    ]
    gg = rig.fk(old, world)
    dirs = [root / "plans" / key, root / "swivel/plans" / key]
    if retry:
        seed_path = root / "remedy/final" / key
        dirs = [
            (
                seed_path
                if surface and (seed_path / "check.json").exists()
                else root / "final" / key
            )
        ]
    candidates = [
        (read(dr / "check.json"), dict(np.load(dr / "worker.npz")))
        for dr in dirs
        if (dr / "check.json").exists()
    ]
    new = {**d, "local": candidates[0][1]["local"].copy()}
    info = {}
    shapes, fit = source_fields(run, key, src)
    for side in "LR":
        js = [
            i
            for i, s in enumerate(rig.names)
            if s.startswith(side + "_")
            and (
                "arm" in s
                or any(
                    f in s
                    for f in (
                        "Clavicle",
                        "Hand",
                        "Thumb",
                        "Index",
                        "Mid",
                        "Ring",
                        "Pinky",
                    )
                )
            )
        ]
        cv, seed = min(candidates, key=lambda a: score(a[0]["landmarks"][side]))
        new["local"][:, js] = seed["local"][:, js]
        base_score = score(cv["landmarks"][side])
        if base_score < 0.12:
            info[side] = "feasible closest solution"
            continue
        arm = ArmSkin(h, side, new["local"], world, True)
        source = ArmSkin(h, side, old, world, True)
        # Extract elbow flexion and the forearm's independent axial pronation.
        R = arm.rest[2].cpu().numpy().T @ new["local"][:, arm.js[2], :3, :3]
        fe = euler(R, "XYZ")
        q = arm.params().cpu().numpy()
        q[:, 5] = fe[:, 0]
        packed = np.column_stack([q, fe[:, 1]])
        step = 2 if retry else 4
        ids = np.unique(np.r_[np.arange(0, n, step), n - 1])
        ni = len(ids)
        stride = 4 if retry else 6
        knots = np.r_[[0] * 4, np.arange(stride, n - 1, stride), [n - 1] * 4]
        B = tensor(BSpline(knots, np.eye(len(knots) - 4), 3)(np.arange(n)))
        ctrl = tensor(
            np.linalg.lstsq(B.cpu().numpy(), packed, rcond=None)[0]
        ).requires_grad_()
        lo = tensor(
            np.r_[
                [-10, -24],
                [-155] * 3,
                3,
                -45,
                -21,
                -41,
                [-55, -69, -55, -3, -3],
                np.tile([-20, -4, -3], 4),
                -81,
            ]
            * D
        )
        hi = tensor(
            np.r_[
                [38, 24],
                [155] * 3,
                143,
                45,
                21,
                41,
                [55, 69, 82, 100, 82],
                np.tile([20, 94, 100], 4),
                81,
            ]
            * D
        )

        def bound(v):
            v = torch.clamp(v, lo, hi)
            sh = v[:, 2:5]
            cl = v[:, :2]
            return torch.cat(
                (
                    cl / (cl.norm(dim=1, keepdim=True) / (42.82 * D)).clamp_min(1),
                    sh / (sh.norm(dim=1, keepdim=True) / (154.8 * D)).clamp_min(1),
                    v[:, 5:],
                ),
                1,
            )

        old_rot = arm.rotations

        def rot(par):
            rr = old_rot(par[:, :26])
            out = rr.clone()
            roll = torch.zeros_like(par[:, :3])
            roll[:, 1] = par[:, 26]
            out[:, 2] = rr[:, 2] @ rotation(roll)
            return out

        arm.rotations = rot
        rng = np.random.default_rng(397)
        cols = np.unique(
            np.r_[
                np.arange(5),
                rng.choice(arm.count, min(170, arm.count), False),
                rng.choice(np.arange(arm.count, len(arm.dom)), 70, False),
            ]
        )
        anchors = None
        if surface:
            from surface_goal import connect

            jj0, vi, xyz = connect(run, src, side, arm, ids, d["source_frame"])
            if len(vi):
                cols = np.unique(np.r_[cols, vi])
                anchors = (jj0, np.searchsorted(cols, vi), tensor(xyz))
        cf = arm.coeff[:, cols].contiguous()
        ref, refg = source.vertices(ids, coef=source.coeff[:, cols])
        wrist = arm.ids[arm.js[3]]
        el = arm.ids[arm.js[2]]
        W = refg[:, wrist]
        E = refg[:, el, :3, 3]
        mask = tensor(phases(src, side, n)[ids])
        weight = 1 + mask * 11
        cadence = tensor(np.diff(ids))[:, None]
        # Targets are the original skinned pads in the original frame. Retain native
        # surface clearance to the fitted table and other available collision fields.
        scene = []
        for name, (f, a, b, T) in shapes.items():
            geom = (f, a, b, T[ids])
            baseline = sdf(ref, geom).detach()
            if baseline.min() < 0.12:
                scene.append((geom, baseline.clamp(min=-0.0015, max=0.004)))
        floor = table_distance(ref, fit).clamp(min=-0.0015, max=0.008) if fit else None
        prior = tensor(packed[ids])
        opt = torch.optim.Adam([ctrl], lr=0.017)
        span = np.searchsorted(ids, ids + 15)
        ii = np.flatnonzero(span < len(ids))
        jj = span[ii]
        arm_cap = tensor(rig.cap[arm.js, 1] * D)
        half_cap = tensor(rig.cap[arm.js, 2] * D)
        for i in range(iterations):
            if i in (int(0.62 * iterations), int(0.85 * iterations)):
                opt.param_groups[0]["lr"] *= 0.46
            v = B[ids] @ bound(ctrl)
            p, g = arm.vertices(ids, v, cf)
            err = (p[:, :5] - ref[:, :5]).square().sum(2)
            held = err * mask
            loss = (
                230 * (err * weight).mean()
                + 68 * held.amax()
                + 0.42 * ((p[:, 5:] - ref[:, 5:]).square()).mean()
            )
            loss += (
                7.5 * (g[:, wrist, :3, 3] - W[:, :3, 3]).square().sum(1).mean()
                + 0.018
                * (g[:, wrist, :3, :3] - W[:, :3, :3]).square().sum((1, 2)).mean()
                + 0.8 * (g[:, el, :3, 3] - E).square().sum(1).mean()
            )
            if retry:
                # Bound the composed wrist rotation as seen by the camera, including
                # shoulder and forearm motion, over short and reach-length windows.
                wr = g[:, wrist, :3, :3]
                for aa, bb, cap in [
                    (slice(1, None), slice(None, -1), cadence[:, 0] * 5.95 * D),
                    (jj, ii, tensor(ids[jj] - ids[ii]) * (64 / 15) * D),
                ]:
                    chord = (
                        (wr[aa] - wr[bb]).square().sum((1, 2)).clamp_min(1e-12).sqrt()
                    )
                    excess = relu(chord - 2 * 2**0.5 * torch.sin(cap / 2))
                    loss += 18 * excess.square().amax() + 24 * excess.square().mean()
                loss += 160 * held.amax() + 450 * (err * mask).mean()
            if anchors is not None:
                ai, aj, tgt = anchors
                gap = (p[ai, aj] - tgt).norm(dim=1)
                loss += (
                    4200 * relu(gap - 0.0015).square().mean()
                    + 450 * relu(gap - 0.004).square().amax()
                )
            loss += (
                0.0005 * (v - prior).square().mean()
                + 0.0007 * (v[:, 6:9] / hi[6:9]).square().mean()
            )
            for geom, clear in scene:
                loss += 125 * relu(clear - sdf(p, geom)).amax(1).square().mean()
            if floor is not None:
                loss += (
                    140 * relu(floor - table_distance(p, fit)).amax(1).square().mean()
                )
            rr = rot(v)
            for a, b, cap, wt in [
                (slice(1, None), slice(None, -1), arm_cap[None] * cadence, 4),
                (
                    jj,
                    ii,
                    half_cap[None] * tensor((ids[jj] - ids[ii]) / 15)[:, None],
                    3.2,
                ),
            ]:
                dr = (rr[a] - rr[b]).square().sum((-1, -2)).clamp_min(1e-12).sqrt()
                violation = relu(dr - 2 * 2**0.5 * torch.sin(cap * 0.48))
                loss += wt * (
                    violation.square().mean() + 0.18 * violation.square().amax()
                )
            vel = torch.diff(v, dim=0) / cadence
            loss += (
                0.4 * vel.square().mean() + 0.6 * torch.diff(vel, dim=0).square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                ctrl.copy_(bound(ctrl))
        with torch.no_grad():
            xx = (B @ bound(ctrl)).cpu().numpy()
        for j, sl, make in [
            (0, [0, 1], lambda x: axis(0, x[:, 0]) @ axis(2, x[:, 1])),
            (1, [2, 3, 4], exp),
            (2, [5, 26], lambda x: axis(0, x[:, 0]) @ axis(1, x[:, 1])),
            (
                3,
                [6, 7, 8],
                lambda x: axis(1, x[:, 0]) @ axis(0, x[:, 1]) @ axis(2, x[:, 2]),
            ),
        ]:
            xx[:, sl] = temporal(xx[:, sl], make, *rig.cap[arm.js[j], 1:])
        rr = rot(tensor(xx)).detach().cpu().numpy()
        for j, k in enumerate(arm.js):
            if j >= 4:
                v = logrot_np(arm.rest[j].cpu().numpy().T @ rr[:, j])
                v = temporal(limit_vector(v, rig.cap[k, 0] * D), exp, *rig.cap[k, 1:])
                rr[:, j] = arm.rest[j].cpu().numpy() @ exp(v)
        proposed = new["local"].copy()
        proposed[:, arm.js, :3, :3] = rr
        trial = {**new, "local": proposed}
        scores = inspect(rig, run, key, trial, gg, t, src)
        if scores["limits_ok"] and (
            retry or score(scores["landmarks"][side]) < base_score
        ):
            new = trial
            info[side] = "contact IK"
        else:
            info[side] = "constrained initial solution"
    report = inspect(rig, run, key, new, gg, t, src)
    out = (
        (root / "surface" if surface else root / "remedy" if retry else root)
        / "final"
        / key
    )
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "worker.npz", **new)
    report.update(
        method=info,
        source_sha256=src["worker_sha256"],
        sha256=hashlib.sha256((out / "worker.npz").read_bytes()).hexdigest(),
    )
    write(out / "check.json", report)
    print(
        key,
        report["limits_ok"],
        info,
        {s: round(report["landmarks"][s]["hold_p95_mm"], 2) for s in "LR"},
        flush=True,
    )


from joints import logrot as logrot_np

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("keys", nargs="+")
    p.add_argument("--iterations", type=int, default=220)
    p.add_argument("--retry", action="store_true")
    a = p.parse_args()
    sys.path.insert(0, str(a.run / "a1-hoi-quality"))
    from quality import Human

    h = Human()
    rig = Rig(a.run)
    for key in a.keys:
        refine(h, rig, a.run, a.root, key, a.iterations, a.retry)
