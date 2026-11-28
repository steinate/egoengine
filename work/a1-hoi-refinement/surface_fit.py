"""Retarget a grasp to the raised door feature or the exposed face of a moving lid."""

import json, sys
import numpy as np
import torch
from scipy.interpolate import make_interp_spline
from scipy.ndimage import gaussian_filter1d
import open3d as o3
from solve_hoi import Hand, Human, HERE, inputs, geometry, field, sdf, tensor, rotation
from surface_skin import surface_skin
from continuous import metrics, ease

KEYS = [
    "close_the_pot",
    "close_the_package",
    "open_the_microwave_right_arm_part1",
    "open_the_microwave_from_scratch",
]


def old_dir(key):
    return HERE / (
        key + ("-local-motion" if key.endswith("scratch") else "-continuous")
    )


def raycast(tri, starts, directions):
    ray = o3.t.geometry.RaycastingScene(nthreads=2)
    ray.add_triangles(
        tri.reshape(-1, 3).astype("f"),
        np.arange(tri.size // 3, dtype="uint32").reshape(-1, 3),
    )
    hit = ray.cast_rays(np.c_[starts, directions].astype("f"))["t_hit"].numpy()
    assert np.isfinite(hit).all(), (starts, directions, hit)
    return starts + hit[:, None] * directions


def target(key, part, tri):
    micro = "microwave" in key
    if not micro:
        if key == "close_the_pot":
            xy = np.array(
                [
                    [-0.052, -0.041],
                    [-0.027, -0.044],
                    [-0.009, -0.045],
                    [0.008, -0.041],
                    [0.023, -0.031],
                ]
            )
        else:
            s = 1 if part == "link1" else -1
            xy = np.array(
                [
                    [0.055, 0.075],
                    [0.025, 0.053],
                    [0.009, 0.05],
                    [-0.008, 0.053],
                    [-0.025, 0.061],
                ]
            ) * [1, s]
        starts = np.c_[xy, np.full(5, 0.30)]
        dirs = np.tile([0.0, 0.0, -1.0], (5, 1))
        pos = raycast(tri, starts, dirs)
        return pos, np.tile([0, 0, 1.0], (5, 1)), None
    d, u = (
        ([0, -1, 0], [1, 0, 0]) if key.endswith("scratch") else ([-1, 0, 0], [0, -1, 0])
    )
    basis = np.asarray([d, u, [0, 0, 1.0]])
    v = tri.reshape(-1, 3) @ basis.T
    edge = v[:, 1].max()
    from scene_contacts import surface

    pp = surface(tri, 90000)[0] @ basis.T
    central = (
        (pp[:, 1] < edge - 0.08)
        & (pp[:, 1] > v[:, 1].min() + 0.045)
        & (np.abs(pp[:, 2]) < 0.065)
    )
    front = np.quantile(pp[central, 0], 0.97)
    # Cast from opposite sides where the feature stands proud of the panel.
    raised = v[v[:, 0] > front + 0.004]
    z = np.clip(np.median(raised[:, 2]), -0.025, 0.04) + np.array(
        [0.016, 0.012, -0.003, -0.018, -0.031]
    )
    depth = front + 0.60 * (v[:, 0].max() - front)
    starts = (
        np.stack(
            [np.full(5, depth), edge + np.array([-0.20, 0.10, 0.10, 0.10, 0.10]), z],
            axis=1,
        )
        @ basis
    )
    norm = np.array([-1, 1, 1, 1, 1])[:, None] * basis[1]
    # A U-shaped handle can have air halfway between the bar and the door.
    # Search the actual bar thickness and require hits for every fingertip.
    for dz in [0, 0.022, -0.022, 0.04, -0.04]:
        for alpha in [0.60, 0.88, 0.94, 0.80, 0.72, 0.42, 0.28, 0.16]:
            pos0 = (
                starts
                + ((alpha - 0.60) * (v[:, 0].max() - front)) * basis[0]
                + dz * basis[2]
            )
            try:
                pos = raycast(tri, pos0, -norm)
            except AssertionError:
                continue
            break
        else:
            continue
        break
    else:
        raise ValueError("No opposed contact surfaces on moving door feature")
    return pos, norm, (basis, front, v.min(0), v.max(0))


def door_clearance(local, door):
    basis, front, lo, hi = door
    p = local @ tensor(basis.T)
    return torch.stack(
        [
            p[:, :, 0] - front,
            p[:, :, 1] - hi[1],
            lo[1] - p[:, :, 1],
            p[:, :, 2] - hi[2],
            lo[2] - p[:, :, 2],
        ],
        -1,
    ).amax(-1)


def run(key):
    old = old_dir(key)
    out = HERE / (key + "-surface-fit")
    out.mkdir(exist_ok=True)
    w = dict(np.load(old / "worker.npz"))
    info = json.load(open(old / "retarget.json"))
    parts, table, _ = geometry(key)
    grids = []
    for name, (tri, m) in parts.items():
        f, lo, hi = field(tri, HERE / key / (name + "-solid-sdf.npz"))
        grids.append((tensor(f)[None, None], tensor(lo), tensor(hi), tensor(m)))
    T = len(w["time"])
    t = np.arange(T)
    result = {}
    for c in info["contacts"]:
        side = c["side"][0].upper()
        if side in result:
            continue
        rows = [r for r in info["contacts"] if r["side"][0].upper() == side]
        human = Human()
        skin, dom, nskin = surface_skin(human, side, False)
        h = Hand(human, side, w["local"], w["world_transform"], skin=skin)
        # Chunk skinning for the long regrasp episode.
        initial = np.concatenate(
            [h.vertices(h.local[i : i + 20]).cpu().numpy() for i in range(0, T, 20)]
        )
        tips = initial[:, h.tips]
        goals = tips.copy()
        weight = np.zeros(T)
        N = np.zeros((T, 5, 3))
        door = None
        for r in rows:
            b, e = r["start"], r["end_exclusive"]
            tri, M = parts[r["link"]]
            tar, norm, door = target(key, r["link"], tri)
            m = M[:, :3, :3]
            world = tar @ m.transpose(0, 2, 1) + M[:, None, :3, 3]
            normal = norm @ m.transpose(0, 2, 1)
            lead, tail = (65, 62) if door is not None else (45, 46)
            gate = ease(np.minimum((t - (b - lead)) / lead, (e + tail - t) / tail))
            approach = (1 - ease((t - (b - lead)) / (lead - 4))) * 0.048 + (
                ease((t - e) / tail)
            ) * 0.045
            approach_dir = (
                normal
                if door is None
                else np.tile((m @ door[0][0])[:, None, :], (1, 5, 1))
            )
            goal = world + approach[:, None, None] * approach_dir
            choose = gate > weight
            goals[choose] = (
                tips[choose] * (1 - gate[choose, None, None])
                + goal[choose] * gate[choose, None, None]
            )
            weight = np.maximum(weight, gate)
            N[choose] = normal[choose]
            N[b:e] = normal[b:e]
        # Full wrist/arm initialization moves the palm with the contact site.
        from surface_wrist import translate_wrist

        active = [0, 1, 2] if door else [1, 2, 3]
        initial_local = h.local.cpu().numpy()
        delta = (goals[:, active] - tips[:, active]).mean(1)
        init = translate_wrist(
            human,
            side,
            initial_local,
            w["world_transform"],
            gaussian_filter1d(delta, 2, axis=0),
        )
        h.local = tensor(init)
        joints = h.arm + h.digits
        knots = np.unique(np.r_[np.arange(0, T, 5), T - 1])
        B = tensor(make_interp_spline(knots, np.eye(len(knots)), k=3)(t))
        params = torch.zeros(
            (len(knots), len(joints), 3), device="cuda", requires_grad=True
        )
        opt = torch.optim.Adam([params], lr=0.028)
        lim = tensor(
            [
                [0.18, 0.18, 0.18],
                [0.58, 0.58, 0.58],
                [0.42, 0.075, 0.075],
                [0.80, 0.80, 0.80],
            ]
            + [[0.28, 0.18, 0.80]] * 15
        )
        digits = np.arange(4) if door else np.arange(1, 5)
        patches = [np.flatnonzero(dom == h.digits[3 * j + 2]) for j in digits]
        # Use a frame stride for gradients, alternating parity covers every source frame.
        m = tensor(parts[rows[0]["link"]][1])
        G = tensor(goals)
        W = tensor(weight)
        normals = tensor(N)
        for it in range(240):
            at = np.arange(it % 3, T, 3)
            control = (B[at] @ params.flatten(1)).reshape(len(at), -1, 3).tanh() * lim
            loc = h.local[at].clone()
            loc[:, joints, :3, :3] = loc[:, joints, :3, :3] @ rotation(control)
            p = h.vertices(loc)
            q = p[:, h.tips]
            g = G[at]
            wgt = W[at]
            n = normals[at]
            distances = ((q - g) * 100).square().sum(-1)
            loss = (distances[:, active] * (0.25 + wgt[:, None])).mean() * 3 + (
                0.23 * distances.mean()
            )
            # Fit a patch of distal skin on each finger, penalize normal gap more than tangent slip.
            for j, ids in zip(digits, patches):
                dv = (p[:, ids] - g[:, None, j]) * 100
                ns = (dv * n[:, None, j]).sum(-1)
                cost = dv.square().sum(-1) + 4 * ns.square()
                patch = cost.topk(min(5, len(ids)), largest=False).values.mean(-1)
                loss += 2.8 * (patch * wgt).mean()
            ds = torch.stack(
                [sdf(p, (grid, lo, hi, mm[at])) for grid, lo, hi, mm in grids]
                + [p[:, :, 2] - table]
            ).amin(0)
            if door:
                lp = (p - m[at, None, :3, 3]) @ m[at, :3, :3]
                ds = torch.minimum(ds, door_clearance(lp, door))
            clearance = torch.zeros_like(ds) + 0.001
            clearance[:, nskin:] = 0.006
            pen = (torch.relu(clearance - ds) * 100).square().amax(1)
            acc = (q[2:] - 2 * q[1:-1] + q[:-2]) * 100 / 7
            loss += (
                16 * (pen.mean() + pen.topk(max(2, len(at) // 13)).values.mean())
                + 3 * acc.square().sum(-1).mean()
                + 0.45 * control.square().mean()
                + 0.7 * (params[1:] - params[:-1]).square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it == 168:
                opt.param_groups[0]["lr"] = 0.009
        with torch.no_grad():
            rot = (B @ params.flatten(1)).reshape(T, -1, 3).tanh() * lim
            loc = h.local.clone()
            loc[:, joints, :3, :3] = loc[:, joints, :3, :3] @ rotation(rot)
            w["local"] = loc.cpu().numpy()
            result[side] = dict(after=metrics(h, loc, rows))
        print(key, side, "solved", flush=True)
    assert all(
        np.array_equal(np.load(old / "worker.npz")[k], w[k])
        for k in ["ego", "front", "time", "source_frame", "world_transform"]
    )
    np.savez_compressed(out / "worker.npz", **w)
    (out / "retarget.json").write_text(json.dumps(info, indent=2))
    (out / "fit.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    for k in sys.argv[1:]:
        run(k)
