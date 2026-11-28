"""Resolve trajectory-wide exterior clearance using the actual distal and palm skin vertices."""

import argparse
import numpy as np
import torch
from scipy.interpolate import BSpline
from torch.nn.functional import relu
from quality import (
    ArmSkin,
    Human,
    HERE,
    LAYOUT,
    tensor,
    read,
    write,
    project_params,
    table_distance,
)
from fit import events, interval, object_data
from solve_hoi import sdf
from vessel_geometry import Exterior, angles
from pathlib import Path


class RetainedForearm(ArmSkin):
    def vertices(self, indices=None, q=None, coef=None):
        self.indices = slice(None) if indices is None else indices
        return super().vertices(indices, q, coef)

    def rotations(self, q):
        result = super().rotations(q)
        if hasattr(self, "elbow_offset"):
            out = result.clone()
            out[:, 2] = result[:, 2] @ self.elbow_offset[self.indices]
            return out
        return result


def refine(h, key, root, polish=False):
    p = root / key
    d = dict(np.load(p / "neck-worker.npz"))
    k = read(p / "neck-review.json")["candidate"]
    target = tensor(np.load(p / "static.npz")["target"][k])
    side = "L" if "_left" in key else "R"
    a = RetainedForearm(h, side, d["local"], d["world_transform"])
    q0 = project_params(a.params())
    a.elbow_offset = (
        a.rotations(q0)[:, 2].transpose(-1, -2) @ a.body[:, a.js[2], :3, :3]
    )
    src = HERE / key / "objects/decanter"
    T = tensor(np.load(src / "field.npz")["T"])
    n = len(T)
    ext = Exterior(np.load(src / "tri.npz")["tri"], T[0, 2, :3].cpu().numpy())
    fit = read(LAYOUT / key / "fit.json")
    b, e = interval(events(fit, side)[0])
    ids = np.unique(np.r_[np.arange(0, n, 3), b, n - 1])
    nt = np.arange(n)
    zgoal = (target @ ext.basis)[:, 2]
    rad = (target @ ext.basis)[:, :2]
    rad = rad / rad.norm(dim=1, keepdim=True)
    # Require thumb and fingertip skin to meet different exterior sectors of the same neck.
    target_axes = rad
    radius = tensor(np.interp(zgoal.cpu().numpy(), ext.h, ext.radius))

    def contact_cost(local, distance, cols):
        coords = local @ ext.basis
        xy = coords[..., :2]
        unit = xy / xy.norm(dim=-1, keepdim=True).clamp_min(0.001)
        values = []
        for j in range(5):
            group = np.flatnonzero(a.dom[cols] == a.js[6 + 3 * j])
            dot = unit[:, group] @ target_axes[j]
            # Narrow enough to require thumb opposition, broad enough to fit real pads.
            zone = relu((0.94 if polish else 0.866) - dot) * radius[j] * 2
            level = relu((coords[:, group, 2] - zgoal[j]).abs() - 0.012)
            gap = distance[:, group] - (0.0002 if polish else 0.0008)
            score = gap.square() + zone.square() + level.square()
            values.append(
                score.topk(7, dim=1, largest=False).values.mean(1)
                if polish
                else score.amin(1)
            )
        return torch.stack(values, 1)

    rng = np.random.default_rng(223)
    fingers = np.concatenate(
        [np.flatnonzero(a.dom == a.js[6 + 3 * j]) for j in range(5)]
    )
    protected = np.r_[
        np.arange(5),
        fingers,
        rng.choice(a.count, 480, False),
        rng.choice(np.arange(a.count, len(a.dom)), 100, False),
    ]
    knots = np.r_[[0] * 4, np.arange(7, n - 1, 7), [n - 1] * 4]
    B = tensor(BSpline(knots, np.eye(len(knots) - 4), 3)(nt))
    ctrl = tensor(np.zeros((B.shape[1], 26))).requires_grad_()
    cap = tensor(np.deg2rad([45.0, 19.0, 40.0]))

    def params(ix):
        q = project_params(q0[ix] + B[ix] @ ctrl)
        return torch.cat([q[:, :6], torch.clamp(q[:, 6:9], -cap, cap), q[:, 9:]], 1)

    def geometry(ix, cf):
        v, g = a.vertices(ix, params(ix), cf)
        local = (v - T[ix, None, :3, 3]) @ T[ix, :3, :3]
        return v, g, local, ext.distance(local)

    w = tensor(np.clip((ids - b + 8) / 8, 0, 1))
    field, lo, hi, other = object_data(key)["redwine_glass"]
    opt = torch.optim.Adam([ctrl], lr=0.0045 if polish else 0.011)
    for it in range(670):
        if it % 50 == 0:
            with torch.no_grad():
                worst = []
                for ix in np.array_split(ids, 8):
                    _, _, _, dist = geometry(ix, a.coeff)
                    worst.extend(
                        dist.topk(12, dim=1, largest=False)
                        .indices.reshape(-1)
                        .cpu()
                        .numpy()
                    )
                cols = np.unique(np.r_[protected, worst]).astype(int)
                cf = a.coeff[:, cols].contiguous()
        if it in (370, 530, 605):
            opt.param_groups[0]["lr"] *= 0.52
        v, g, local, dist = geometry(ids, cf)
        bad = relu((0.0006 if polish else 0.0022) - dist).amax(1).square()
        contact = contact_cost(local, dist, cols)
        loss = (
            1150 * (bad.mean() + 0.32 * bad.amax())
            + 150
            * (
                (
                    1.9 * contact[:, 0]
                    + contact[:, 1:3].sum(1)
                    + 0.3 * contact[:, 3:].sum(1)
                )
                * w
            ).mean()
        )
        if polish:
            primary = contact[:, 0] + contact[:, 1:3].min(1).values
            loss += 730 * (primary * w).mean() + 180 * (primary * w).amax()
        loss += (
            150 * relu(0.003 - table_distance(v, fit)).amax(1).square().mean()
            + 220
            * relu(0.003 - sdf(v, (field, lo, hi, other[ids]))).amax(1).square().mean()
        )
        W = g[:, a.ids[a.js[3]], :3, :3]
        rel = T[ids, :3, :3].transpose(-1, -2) @ W
        local_w = local[:, :5]
        dwell = w[1:] * w[:-1]
        loss += (
            95 * ((torch.diff(local_w, dim=0).square().sum(2).mean(1)) * dwell).mean()
            + 0.14 * ((torch.diff(rel, dim=0).square().sum((1, 2))) * dwell).mean()
        )
        q = params(ids)
        dq = torch.diff(q, dim=0) / tensor(np.diff(ids))[:, None]
        loss += (
            0.8 * dq.square().mean()
            + 0.001 * ctrl.square().mean()
            + 0.004 * ctrl[:, :9].square().mean()
        )
        gap = np.searchsorted(ids, ids + 15)
        i = np.flatnonzero(gap < len(ids))
        j = gap[i]
        loss += 0.8 * relu((q[j, 6:9] - q[i, 6:9]).norm(dim=1) - 0.59).square().mean()
        loss += (
            0.25
            * relu((W[j] - W[i]).square().sum((1, 2)).clamp_min(1e-12).sqrt() - 1.10)
            .square()
            .mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        a.indices = slice(None)
        d["local"][:, a.js, :3, :3] = a.rotations(params(nt)).cpu().numpy()
        depth = []
        contact = []
        world = []
        table = []
        receiving = []
        local_xyz = []
        for ix in np.array_split(nt, 32):
            v, g, loc, dist = geometry(ix, a.coeff)
            depth.extend(dist.amin(1).cpu().numpy())
            contact.extend(
                contact_cost(loc, dist, np.arange(len(a.dom))).sqrt().cpu().numpy()
            )
            local_xyz.extend(loc[:, :5].cpu().numpy())
            world.extend(g[:, a.ids[a.js[3]], :3, :3].cpu().numpy())
            table.extend(table_distance(v, fit).amin(1).cpu().numpy())
            receiving.extend(sdf(v, (field, lo, hi, other[ix])).amin(1).cpu().numpy())
    A = np.asarray(contact)
    dep = np.array(depth)
    G = np.array(world)
    R = d["local"][:, a.js[3], :3, :3]
    ok = (A[:, 0] < 0.004) & (A[:, 1:3].min(1) < 0.004)
    orig = np.load(read(p / "source.json")["worker"])
    for name in set(d) - {"local"}:
        np.testing.assert_array_equal(d[name], orig[name])
    stats = {
        "max_inside_mm": round(float(max(0, -dep.min() * 1000)), 2),
        "worst_frame": int(dep.argmin()),
        "inside_gt3mm_frames": int((dep < -0.003).sum()),
        "opposed_fraction": round(float(ok[b:e].mean()), 4),
        "median_patch_mm": (1000 * np.median(A[b:e], axis=0)).round(2).tolist(),
        "world_step_deg": round(float(angles(G[:-1], G[1:]).max()), 2),
        "local_step_deg": round(float(angles(R[:-1], R[1:]).max()), 2),
        "half_second_local_deg": round(float(angles(R[:-15], R[15:]).max()), 2),
        "half_second_world_deg": round(float(angles(G[:-15], G[15:]).max()), 2),
        "table_clearance_mm": round(float(min(table) * 1000), 2),
        "glass_clearance_mm": round(float(min(receiving) * 1000), 2),
        "candidate": k,
    }
    write(p / "clearance.json", stats)
    np.savez_compressed(p / "worker.npz", **d)
    print(key, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("key")
    p.add_argument("--polish", action="store_true")
    a = p.parse_args()
    refine(Human(), a.key, a.root, a.polish)
