"""Build an external neck wrap and follow it with a continuous, bounded arm trajectory."""

import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from torch.nn.functional import relu
from quality import (
    ArmSkin,
    Human,
    HERE,
    LAYOUT,
    RUN,
    tensor,
    read,
    write,
    project_params,
)
from fit import events, interval
from solve_hoi import rotation
from vessel_geometry import Exterior, angles


def mixrot(a, b, w):
    delta = Rotation.from_matrix(a.swapaxes(-1, -2) @ b).as_rotvec()
    return a @ Rotation.from_rotvec(delta * w[:, None]).as_matrix()


def build(h, key, out):
    source = read(out / key / "source.json")
    asset = dict(np.load(source["worker"]))
    side = "L" if "_left_arm" in key else "R"
    a = ArmSkin(h, side, asset["local"], asset["world_transform"])
    folder = HERE / key / "objects/decanter"
    T = np.load(folder / "field.npz")["T"]
    n = len(T)
    surf = Exterior(np.load(folder / "tri.npz")["tri"], T[0, 2, :3])
    b, e = interval(events(read(LAYOUT / key / "fit.json"), side)[0])
    wrist = a.ids[a.js[3]]
    q = a.params()
    pads, G = a.vertices(coef=a.coeff[:, :5])
    old = G[:, wrist].cpu().numpy()
    H = np.linalg.inv(T) @ old
    rel = (pads.cpu().numpy() - T[:, None, :3, 3]) @ T[:, :3, :3]
    target = surf.anchors(np.median(rel[b:e], axis=0))
    rng = np.random.default_rng(677)
    N = 72
    refs = np.linspace(b + 10, e - 1, N).astype(int)
    hh = tensor(H[refs])
    qq = q[refs].clone()
    # Fit an opposed grasp in the hand frame before placing it on the glass.
    # Starting inside the cavity gives even an exact signed distance a poor local optimum.
    from worker_pads import CLOSED

    qq[:, 9:] = project_params(
        torch.cat(
            [qq[:, :9], tensor(np.tile(CLOSED, (N, 1)) + rng.normal(0, 0.18, (N, 17)))],
            1,
        )
    )[:, 9:]
    digit = qq[:, 9:].clone().requires_grad_()
    rv = torch.zeros((N, 3), device="cuda", requires_grad=True)
    shift = torch.zeros((N, 3), device="cuda", requires_grad=True)
    az = np.deg2rad(np.tile([0, 30, -30, 60, -60, 90, -90, 135, -135], 8))
    A = Rotation.from_rotvec(az[:, None] * T[0, 2, :3]).as_matrix()
    targets = np.repeat(target[None], N, axis=0) @ surf.B
    targets[N // 2 :, :, 2] = (
        2 * targets[N // 2 :, :, 2].mean(1, keepdims=True) - targets[N // 2 :, :, 2]
    )
    # Include the reflected wrap order as well as different approach azimuths.
    for idx in range(0, N, 2):
        u = targets[idx, 0, :2].copy()
        u /= np.linalg.norm(u)
        targets[idx, :, :2] = targets[idx, :, :2] @ (2 * np.outer(u, u) - np.eye(2))
    targets = (targets @ surf.B.T) @ A.transpose(0, 2, 1)
    goals = tensor(targets)
    v, g = a.vertices(refs, qq, a.coeff[:, :5])
    w = g[:, wrist]
    x = ((v - w[:, None, :3, 3]) @ w[:, :3, :3]).cpu().numpy()
    weights = np.array([0.36, 0.22, 0.22, 0.13, 0.07])[None, :, None]
    xm = (weights * x).sum(1, keepdims=True)
    ym = (weights * targets).sum(1, keepdims=True)
    U, _, V = np.linalg.svd(((x - xm) * weights).transpose(0, 2, 1) @ (targets - ym))
    U[:, :, -1] *= np.linalg.det(U @ V)[:, None]
    rr = U @ V
    init = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
    init[:, :3, :3] = rr.transpose(0, 2, 1)
    init[:, :3, 3] = (ym - xm @ rr)[:, 0]
    hh = tensor(init)
    opt = torch.optim.Adam(
        [{"params": [digit, rv], "lr": 0.025}, {"params": [shift], "lr": 0.0009}]
    )
    persistent = np.array([], int)

    def geom(coeff):
        pars = project_params(torch.cat([qq[:, :9], digit], 1))
        v, g = a.vertices(refs, pars, coeff)
        W = g[:, wrist]
        xyz = (v - W[:, None, :3, 3]) @ W[:, :3, :3]
        rot = rotation(rv) @ hh[:, :3, :3]
        return xyz @ rot.transpose(1, 2) + hh[:, None, :3, 3] + shift[:, None], rot

    for it in range(520):
        if it % 55 == 0:
            with torch.no_grad():
                v, _ = geom(a.coeff[:, : a.count])
                persistent = (
                    (-surf.distance(v)).topk(9, dim=1).indices.unique().cpu().numpy()
                )
            cols = np.unique(
                np.r_[np.arange(5), rng.choice(a.count, 430, False), persistent]
            )
            cf = a.coeff[:, cols]
        pts, rot = geom(cf)
        d = surf.distance(pts)
        err = (pts[:, :5] - goals).square().sum(2)
        loss = (
            170 * (err.mean(1) + 0.9 * err[:, 0] + 0.4 * err.amax(1))
            + 1300 * relu(0.0018 - d).amax(1).square()
            + 25 * relu(-d).square().mean(1)
        )
        loss += 0.00004 * (digit - qq[:, 9:]).square().mean(
            1
        ) + 0.00003 * rv.square().mean(1)
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
        with torch.no_grad():
            digit.copy_(project_params(torch.cat([qq[:, :9], digit], 1))[:, 9:])
        if it in (325, 440):
            for group in opt.param_groups:
                group["lr"] *= 0.45
    with torch.no_grad():
        v, rot = geom(a.coeff[:, : a.count])
        ds = surf.distance(v).amin(1).cpu().numpy()
        joints = project_params(torch.cat([qq[:, :9], digit], 1))[:, 9:].cpu().numpy()
        Hs = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
        Hs[:, :3, :3] = rot.cpu().numpy()
        Hs[:, :3, 3] = (hh[:, :3, 3] + shift).cpu().numpy()
        per = (v[:, :5] - goals).norm(dim=2).cpu().numpy()
    hand_target = T[None] @ Hs[:, None]
    sh = G[:, a.ids[a.js[1]], :3, 3].cpu().numpy()
    reach = np.linalg.norm(hand_target[:, :, :3, 3] - sh[None], axis=2)
    shoulder_pen = np.maximum(0, reach[:, b:e].max(1) - 0.495)
    prior = np.mean(
        np.linalg.norm(hand_target[:, b:e, :3, 3] - old[None, b:e, :3, 3], axis=2),
        axis=1,
    )
    orient = np.mean(
        angles(
            hand_target[:, b:e:12, :3, :3].reshape(-1, 3, 3),
            np.broadcast_to(
                old[None, b:e:12, :3, :3], hand_target[:, b:e:12, :3, :3].shape
            ).reshape(-1, 3, 3),
        ).reshape(N, -1),
        axis=1,
    )
    ranks = (
        per.mean(1)
        + 0.7 * per[:, 0]
        + 0.25 * per.max(1)
        + 14 * np.maximum(0, -ds)
        + shoulder_pen
        + prior * 0.10
        + 0.00030 * orient
    )
    rank = np.argsort(ranks)
    cache = out / key / "static.npz"
    np.savez_compressed(
        cache,
        H=Hs[rank],
        digits=joints[rank],
        target=goals.cpu().numpy()[rank],
        depth=ds[rank],
        tip=per[rank],
        rank=ranks[rank],
    )
    print(key, "static", ds[rank[:4]], per[rank[:4]].max(1), flush=True)


def fit_arm(h, key, out, candidates):
    from quality import axis
    from scipy.interpolate import BSpline
    from cup_search import ease

    src = read(out / key / "source.json")
    asset = dict(np.load(src["worker"]))
    side = "L" if "_left_arm" in key else "R"
    arm = ArmSkin(h, side, asset["local"], asset["world_transform"])
    obj = HERE / key / "objects/decanter"
    T = np.load(obj / "field.npz")["T"]
    n = len(T)
    ext = Exterior(np.load(obj / "tri.npz")["tri"], T[0, 2, :3])
    pool = np.load(out / key / "static.npz")
    b, e = interval(events(read(LAYOUT / key / "fit.json"), side)[0])
    t = np.arange(n)
    wrist = arm.ids[arm.js[3]]
    q0 = arm.params().cpu().numpy()
    _, GG = arm.vertices(coef=arm.coeff[:, :1])
    old = GG[:, wrist].cpu().numpy()
    ids = np.unique(np.r_[np.arange(0, n, 4), n - 1, b])
    step = tensor(np.diff(ids))[:, None]
    knots = np.r_[[0] * 4, np.arange(10, n - 1, 10), [n - 1] * 4]
    basis = BSpline(knots, np.eye(len(knots) - 4), 3)(t)
    B = tensor(basis[ids])
    activate = ease((t - b + 64) / 55)
    closure = ease((t - b + 20) / 19)
    # Blend from one fixed starting orientation to the target; avoid framewise quaternion branch switches.
    bind = old[0]
    first = old[0, :3, :3]
    Tt = tensor(T)
    best = None
    top = None
    for k in candidates:
        W = T @ pool["H"][k]
        w = W.copy()
        w[:b, :3, :3] = mixrot(
            np.repeat(first[None], b, 0), W[:b, :3, :3], activate[:b]
        )
        # Clearance waypoint is on the wrist side of the neck. Seat the hand laterally.
        basis_obj = ext.B
        off = pool["H"][k, :3, 3].copy()
        off -= T[0, 2, :3] * (off @ T[0, 2, :3])
        off /= np.linalg.norm(off)
        w[:, :3, 3] = (
            old[0, :3, 3] * (1 - activate[:, None])
            + W[:, :3, 3] * activate[:, None]
            + (T[:, :3, :3] @ off) * (0.060 * np.sin(np.pi * activate))[:, None]
        )
        w[:, :3, 3] += (T[:, :3, :3] @ off) * (0.024 * (activate - closure))[:, None]
        hold = pool["digits"][k]
        opened = hold.copy()
        opened[[3, 4, 6, 7, 9, 10, 12, 13, 15, 16]] *= 0.4
        fingers = (1 - activate[:, None]) * q0[:1, 9:] + activate[:, None] * (
            (1 - closure[:, None]) * opened + closure[:, None] * hold
        )
        # Nine arm coordinates plus actual forearm pronation about elbow-to-wrist axis.
        source = tensor(
            np.linalg.lstsq(
                basis, np.column_stack((q0[:, :9], np.zeros(n))), rcond=None
            )[0]
        )
        ctl = source.clone().requires_grad_()
        limits = tensor(np.deg2rad([45.0, 19.0, 40.0]))
        axis_np = asset["local"][0, arm.js[3], :3, 3].copy()
        axis_np /= np.linalg.norm(axis_np)
        tw = tensor(axis_np)
        base_f = tensor(fingers[ids])
        ind = tensor(w[ids])
        cl = arm.ids[arm.js[0]]

        def bound(q):
            arm_q = project_params(
                torch.cat((q[:, :9], torch.zeros((len(q), 17), device="cuda")), 1)
            )[:, :9]
            return torch.cat(
                (
                    arm_q[:, :6],
                    torch.clamp(arm_q[:, 6:9], -limits, limits),
                    q[:, 9:].clamp(-1.38, 1.38),
                ),
                1,
            )

        def solve_local(par, fg, a):
            poses = a.rotations(torch.cat((par[:, :9], fg), 1)).clone()
            poses[:, 2] = poses[:, 2].clone() @ rotation(tw * par[:, 9:])
            return poses

        def wrist_fk(par, fg):
            mats = solve_local(par, fg, arm)
            # Arm chain is clavicle, humerus, forearm and hand, all immediate descendants.
            g = GG[ids, cl] @ torch.linalg.inv(arm.body[ids, arm.js[0]])
            for j in range(4):
                m = arm.body[ids, arm.js[j]].clone()
                m[:, :3, :3] = mats[:, j]
                g = g @ m
            return g

        opt = torch.optim.Adam([ctl], lr=0.038)
        for i in range(510):
            if i in (330, 440):
                opt.param_groups[0]["lr"] *= 0.4
            par = B @ bound(ctl)
            pred = wrist_fk(par, base_f)
            xyz = (pred[:, :3, 3] - ind[:, :3, 3]).square().sum(1)
            rot = (pred[:, :3, :3] - ind[:, :3, :3]).square().sum((1, 2))
            err = 1350 * xyz + 3.8 * rot
            vel = torch.diff(par, dim=0) / step
            loss = (
                err.mean()
                + 0.09 * err.amax()
                + 0.001 * (par[:, 6:9] / limits).square().mean()
                + 0.0005 * (par[:, :6] - tensor(q0[ids, :6])).square().mean()
                + 0.7 * vel.square().mean()
                + 3 * relu(vel.abs() - 0.048).square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                ctl.copy_(bound(ctl))
        with torch.no_grad():
            par = tensor(basis) @ bound(ctl)
            mats = solve_local(par, tensor(fingers), arm).cpu().numpy()
        d = {**asset, "local": asset["local"].copy()}
        d["local"][:, arm.js, :3, :3] = mats
        # Spread twist visually across the auxiliary forearm skin bones. They are not wrist ancestors.
        for bn in ("ForearmTwist01", "ForearmTwist02"):
            ix = h.idx(side + "_" + bn)
            twist = Rotation.from_rotvec(
                -0.33 * par[:, 9:].cpu().numpy() * axis_np
            ).as_matrix()
            d["local"][:, ix, :3, :3] = h.rest[ix, :3, :3] @ twist
        check = ArmSkin(h, side, d["local"], d["world_transform"])
        worst = []
        op = []
        dist = []
        orients = []
        wrist_path = []
        target = pool["target"][k]
        for ix in np.array_split(t, 30):
            v, g = check.vertices(ix)
            local = (v - Tt[ix, None, :3, 3]) @ Tt[ix, :3, :3]
            worst.extend(ext.distance(local).amin(1).cpu().numpy())
            orients.extend(g[:, wrist, :3, :3].cpu().numpy())
            wrist_path.extend(g[:, wrist, :3, 3].cpu().numpy())
            all_d = []
            for jj in range(5):
                cols = np.flatnonzero(check.dom == check.js[6 + 3 * jj])
                all_d.append(
                    (local[:, cols] - tensor(target[jj]))
                    .norm(dim=2)
                    .amin(1)
                    .cpu()
                    .numpy()
                )
            all_d = np.stack(all_d, 1)
            dist.extend(all_d)
            op.extend((all_d[:, 0] < 0.006) & (all_d[:, 1:].min(1) < 0.006))
        worst = np.array(worst)
        dist = np.array(dist)
        R = d["local"][:, arm.js[3], :3, :3]
        G = np.array(orients)
        report = {
            "max_inside_mm": float(max(0, -worst.min() * 1000)),
            "worst_frame": int(worst.argmin()),
            "inside_gt3mm_frames": int((worst < -0.003).sum()),
            "opposition": float(np.mean(op[b:e])),
            "median_digit_patch_mm": (1000 * np.median(dist[b:e], axis=0))
            .round(2)
            .tolist(),
            "max_local_step_deg": float(angles(R[:-1], R[1:]).max()),
            "max_local_half_second_deg": float(angles(R[:-15], R[15:]).max()),
            "max_world_step_deg": float(angles(G[:-1], G[1:]).max()),
            "max_ee_error_mm": float(
                1000 * np.linalg.norm(np.array(wrist_path) - w[:, :3, 3], axis=1).max()
            ),
            "candidate": int(k),
        }
        score = (
            report["max_inside_mm"]
            + 40 * (1 - report["opposition"])
            + np.maximum(0, report["max_local_step_deg"] - 5)
        )
        print(key, k, report, flush=True)
        if best is None or score < best:
            best = score
            top = report
            np.savez_compressed(out / key / "neck-worker.npz", **d)
            write(out / key / "neck-review.json", report)
        if (
            report["max_inside_mm"] < 1.6
            and report["opposition"] > 0.97
            and report["max_local_step_deg"] < 4
        ):
            break
    return top


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=7)
    args = p.parse_args()
    h = Human()
    if not (args.out / args.key / "static.npz").exists():
        build(h, args.key, args.out)
    fit_arm(h, args.key, args.out, range(args.start, args.start + args.count))
