"""Optimize sampled Worker skin contact in world metres, across a complete published episode."""

import argparse
import hashlib
import json
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scene_contacts import (
    HERE,
    SOURCE,
    MODES,
    candidate,
    cone_residual,
    field,
    geometry,
    inputs,
    surface,
    unit,
)
from worker_skin import load_skin
from human_control import Human
from reach import initialize
from access import accessible


def tensor(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def rotation(v):
    x, y, z = v.unbind(-1)
    zero = x * 0
    k = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(*x.shape, 3, 3)
    a = torch.linalg.vector_norm(v, dim=-1)[..., None, None]
    return (
        torch.eye(3, device=v.device)
        + torch.sinc(a / np.pi) * k
        + 0.5 * torch.sinc(a / (2 * np.pi)) ** 2 * (k @ k)
    )


class Hand:
    def __init__(self, h, side, local, world, dense=False, skin=None):
        self.h = h
        self.side = side
        self.sign = 1 if side == "R" else -1
        self.arm = [
            h.idx(side + "_" + j) for j in ("Clavicle", "Upperarm", "Forearm", "Hand")
        ]
        self.digits = [
            h.idx(side + "_" + name + str(i)) for name in h.fingers for i in (1, 2, 3)
        ]
        self.local = tensor(local)
        self.rest = tensor(h.rest)
        self.world = tensor(world)
        skin = load_skin(h, side, dense) if skin is None else skin
        self.tips = skin["tips"]
        self.ids = torch.as_tensor(skin["ids"], device="cuda")
        self.offset = tensor(skin["offset"])
        self.weights = tensor(skin["weight"])
        selected = set(skin["ids"][skin["weight"] > 0].tolist()) | set(
            self.arm + self.digits
        )
        for j in list(selected):
            while h.parents[j] >= 0:
                j = int(h.parents[j])
                selected.add(j)
        depths = {}
        for j in sorted(selected):
            depths[j] = depths.get(h.parents[j], -1) + 1
        levels = [
            [j for j, v in depths.items() if v == d]
            for d in range(max(depths.values()) + 1)
        ]
        self.levels = [
            (l, [levels[d - 1].index(h.parents[j]) for j in l] if d else [])
            for d, l in enumerate(levels)
        ]
        lookup = {j: i for i, j in enumerate(sum(levels, []))}
        self.ids = torch.as_tensor(
            np.vectorize(lambda j: lookup.get(j, 0))(skin["ids"]), device="cuda"
        )

    def pose(self, arm, finger):
        loc = self.local.clone()
        bounds = tensor(
            [
                [0.22, 0.18, 0.25],
                [0.95, 0.95, 0.95],
                [0.85, 0.06, 0.06],
                [0.75, 1.05, 0.80],
            ]
        )
        delta = rotation(arm.tanh() * bounds)
        loc[:, self.arm, :3, :3] = self.local[:, self.arm, :3, :3] @ delta
        sign = self.sign
        zeros = finger[:, 0] * 0

        def axis(k, v):
            return rotation(torch.stack([v if i == k else zeros for i in range(3)], -1))

        f = finger
        mats = [
            axis(0, f[:, 0]) @ axis(1, sign * f[:, 1]) @ axis(2, sign * f[:, 2]),
            axis(2, sign * f[:, 3]),
            axis(2, sign * f[:, 4]),
        ]
        for i in range(5, 17, 3):
            mats.extend(
                [
                    axis(0, f[:, i]) @ axis(2, sign * f[:, i + 1]),
                    axis(2, sign * f[:, i + 2]),
                    axis(2, sign * 0.65 * f[:, i + 2]),
                ]
            )
        loc[:, self.digits, :3, :3] = self.rest[self.digits, :3, :3] @ torch.stack(
            mats, 1
        )
        return loc

    def vertices(self, loc):
        levels = []
        for joints, parents in self.levels:
            p = levels[-1][:, parents] if parents else self.world
            levels.append(p @ loc[:, joints])
        g = torch.cat(levels, 1)[:, self.ids]
        return (
            (
                (g[:, :, :, :3, :3] @ self.offset[..., None]).squeeze(-1)
                + g[:, :, :, :3, 3]
            )
            * self.weights[..., None]
        ).sum(2)


def sdf(points, geom):
    grid, lo, hi, m = geom
    local = (points - m[:, :3, 3][:, None]) @ m[:, :3, :3]
    uv = (local - lo) / (hi - lo) * 2 - 1
    dist = F.grid_sample(
        grid, uv[None, None], padding_mode="border", align_corners=True
    ).reshape(points.shape[:2])
    return dist + torch.linalg.vector_norm(
        F.relu(lo - local) + F.relu(local - hi), dim=-1
    )


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def goals(specs, parts, baseline, grids=None, table=0):
    N = len(baseline)
    time = np.arange(N)
    target = np.zeros((N, 5, 3))
    weight = np.zeros((N, 5))
    grip = np.zeros(N)
    records = []
    cones = []
    for c, part, mode in specs:
        tri, mat = parts[part]
        pts, normals = surface(tri, 45000)
        tree = cKDTree(pts)
        for b, e in zip(
            np.atleast_1d(c.get("starts", c["start"])),
            np.atleast_1d(c.get("ends", c["end"])),
        ):
            b, e = int(b), int(e)
            anchor = (
                accessible(c, b, e, part, mode, parts, grids, table)
                if grids
                else c["anchor"]
            )
            p, n, q, m = candidate(tri, mat, anchor, mode, b, e)
            ref = (b + e - 1) // 2
            old = (baseline[ref] - mat[ref, :3, 3]) @ mat[ref, :3, :3]
            normals0 = []
            digits = []
            pads = []
            if q is not None:
                if np.linalg.norm(old[0] - q) + np.linalg.norm(
                    old[1] - p
                ) < np.linalg.norm(old[0] - p) + np.linalg.norm(old[1] - q):
                    p, q, n, m = q, p, m, n
                digits = [0, 1, 2]
                pads = [p, q]
                normals0 = [n, m]
                delta = old[2] - old[1]
                delta = unit(delta - m * (m @ delta))
                ideal = q + delta * 0.014
                ix = tree.query_ball_point(ideal, 0.024)
                j = (
                    min(
                        ix,
                        key=lambda j: np.linalg.norm(pts[j] - ideal)
                        + 0.012 * (1 - normals[j] @ m),
                    )
                    if ix
                    else tree.query(ideal)[1]
                )
                pads.append(pts[j])
                normals0.append(normals[j])
            else:
                digits = [1, 2, 3]
                t = old[3] - old[1]
                t = unit(t - n * (n @ t))
                for off in [-0.015, 0, 0.015]:
                    ideal = p + off * t
                    ix = tree.query_ball_point(ideal, 0.02)
                    j = (
                        min(
                            ix,
                            key=lambda j: np.linalg.norm(pts[j] - ideal)
                            + 0.015 * (1 - normals[j] @ n),
                        )
                        if ix
                        else tree.query(ideal)[1]
                    )
                    pads.append(pts[j])
                    normals0.append(n if n @ normals[j] < 0 else normals[j])
            # Establish a pregrasp outside the moving surface and unload before withdrawal.
            gate = smooth((time - b + 27) / 18) * smooth((e + 18 - time) / 18)
            close = smooth((time - b + 12) / 11) * smooth((e + 9 - time) / 10)
            grip = np.maximum(grip, close)
            for k, pt, normal in zip(digits, pads, normals0):
                world = mat[:, :3, :3] @ pt + mat[:, :3, 3]
                displacement = (mat[:, :3, :3] @ normal) * (
                    0.001 + 0.030 * (1 - close)
                )[:, None]
                # Approach and exit on the operator side, avoiding the hinge sweep.
                displacement += (1 - close)[:, None] * np.array([0.0, -0.029, 0.022])
                accept = gate > weight[:, k]
                target[accept, k] = (world + displacement)[accept]
                weight[accept, k] = gate[accept]
            force = np.array([0.0, 0.0, 1.0]) @ mat[ref, :3, :3]
            cones.append(
                cone_residual(pads, normals0, force, np.zeros(3), np.mean(pads, axis=0))
                if mode in ("lift", "food")
                else None
            )
            records.append(
                dict(
                    start=b,
                    end_exclusive=e,
                    side=str(c["side"]),
                    mode=mode,
                    link=part,
                    digits=digits,
                    points=np.asarray(pads).tolist(),
                    normals=np.asarray(normals0).tolist(),
                )
            )
    return tensor(target), tensor(weight), tensor(grip), records, cones


def metrics(points, hand, geoms, table, target, w):
    gaps = (points[:, hand.tips] - target).norm(dim=-1)[w > 0.99]
    ds = torch.stack([sdf(points, g) for g in geoms] + [points[:, :, 2] - table]).amin(
        0
    )
    deep = F.relu(-ds).amax(1)
    return dict(
        pad_median_mm=round(float(gaps.median() * 1000), 2) if gaps.numel() else None,
        pad_p95_mm=(
            round(float(torch.quantile(gaps, 0.95) * 1000), 2) if gaps.numel() else None
        ),
        worst_skin_depth_mm=round(float(deep.max() * 1000), 2),
        initial_depth_mm=round(float(deep[0] * 1000), 2),
        frames_over_5mm=int((deep > 0.005).sum()),
        frames=len(points),
    )


def refine(h, side, local, world, specs, parts, geoms, table, iterations, grids=None):
    hand = Hand(h, side, local, world)
    with torch.no_grad():
        old = hand.vertices(hand.local)
    target, w, grip, records, cones = goals(
        specs, parts, old[:, hand.tips].cpu().numpy(), grids, table
    )
    # Temporal knots reduce frame-to-frame jitter and keep grasp parameters coupled across time.
    T = len(local)
    K = (T + 2) // 3 + 1
    av = torch.zeros((K, 12), device="cuda", requires_grad=True)
    fv = torch.zeros((K, 17), device="cuda", requires_grad=True)

    def interpolate(v):
        return F.interpolate(v.T[None], size=T, mode="linear", align_corners=True)[0].T

    optimizer = torch.optim.Adam([av, fv], lr=0.036)
    before = metrics(old, hand, geoms, table, target, w)
    if iterations >= 180:
        aligned = initialize(
            h,
            side,
            local,
            world,
            old[:, hand.tips].cpu().numpy(),
            target.cpu().numpy(),
            w.cpu().numpy(),
            table,
        )
        hand.local = tensor(aligned)
        with torch.no_grad():
            idle_target = hand.vertices(hand.local)[:, hand.tips]
    else:
        idle_target = old[:, hand.tips]
    lo = tensor([-1, -1.3, -1, 0, 0] + [-0.38, 0, 0] * 4)
    hi = tensor([1, 1.3, 1.5, 1.6, 1.5] + [0.38, 1.65, 1.85] * 4)
    idle = tensor([0, 0.12, 0.18, 0.22, 0.22] + [0, 0.22, 0.28] * 4)
    close = tensor([0.05, 0.30, 0.50, 0.65, 0.58] + [0, 0.70, 0.82] * 4)
    if specs and all(s[2] in ("push", "press", "fold") for s in specs):
        close = tensor([0, 0.16, 0.28, 0.34, 0.27] + [0, 0.27, 0.30] * 4)
    prior = idle + (close - idle) * grip[:, None]
    nominal = torch.logit(((prior - lo) / (hi - lo)).clamp(0.01, 0.99))
    active = (w.amax(1) > 0).float()
    for step in range(iterations + 1):
        a = interpolate(av).reshape(T, 4, 3)
        finger = lo + (hi - lo) * torch.sigmoid(nominal + interpolate(fv))
        loc = hand.pose(a, finger)
        pts = hand.vertices(loc)
        pads = pts[:, hand.tips]
        dist = torch.stack([sdf(pts, g) for g in geoms] + [pts[:, :, 2] - table]).amin(
            0
        )
        pen = F.relu(0.0025 - dist)
        contact = (
            ((pads - target) * 100).square().sum(-1) * w
        ).sum() / w.sum().clamp_min(1)
        clearance = (pen * 100).square()
        collision = (
            clearance.topk(8, dim=1).values.mean() + 0.7 * clearance.amax(1).mean()
        )
        idle_loss = (
            ((pads - idle_target) * 100).square().sum(-1).mean(1) * (1 - active)
        ).mean()
        motion = (
            (
                (pts[2:, hand.tips] - 2 * pts[1:-1, hand.tips] + pts[:-2, hand.tips])
                * 100
            )
            .square()
            .mean()
        )
        poseprior = a.square().mean() + 0.3 * (finger - prior).square().mean()
        loss = (
            1.65 * contact
            + 7 * collision
            + 0.5 * clearance.amax(1).topk(max(1, T // 30)).values.mean()
            + 0.09 * idle_loss
            + 0.35 * poseprior
            + 4 * motion
            + 2 * (av[1:] - av[:-1]).square().mean()
        )
        if step == iterations:
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == int(0.72 * iterations):
            optimizer.param_groups[0]["lr"] *= 0.45
    with torch.no_grad():
        after = metrics(pts, hand, geoms, table, target, w)
    print(side, before, after, flush=True)
    return (
        loc.detach().cpu().numpy(),
        dict(before=before, after=after, upward_unit_load_residual=cones),
        records,
    )


def run(key, iterations):
    out = HERE / (
        key
        + (
            "-motion"
            if iterations >= 450
            else (
                "-final"
                if iterations >= 300
                else "-refined" if iterations >= 180 else ""
            )
        )
    )
    out.mkdir(exist_ok=True)
    parts, table, raw = geometry(key)
    src, ep = inputs(key)
    data = dict(np.load(SOURCE / key / "worker.npz"))
    local = data["local"]
    N = len(raw["frame_index"])
    if key == "close_the_laptop":
        # Resample the warm start only. Published time and rigid links come from the replacement episode.
        x = np.linspace(0, len(local) - 1, N)
        a = x.astype(int)
        b = np.minimum(a + 1, len(local) - 1)
        u = x - a
        base = local[a].copy()
        ra = Rotation.from_matrix(local[a, :, :3, :3].reshape(-1, 3, 3))
        rb = Rotation.from_matrix(local[b, :, :3, :3].reshape(-1, 3, 3))
        base[:, :, :3, :3] = (
            (
                ra
                * Rotation.from_rotvec(
                    (ra.inv() * rb).as_rotvec() * np.repeat(u, local.shape[1])[:, None]
                )
            )
            .as_matrix()
            .reshape(N, -1, 3, 3)
        )
        base[:, :, :3, 3] = (
            local[a, :, :3, 3] * (1 - u[:, None, None])
            + local[b, :, :3, 3] * u[:, None, None]
        )
        local = base

        def center(path):
            c = np.load(path)
            return np.median(c["anchor"][int(c["start"]) : int(c["end"])], axis=0)

        shift = center(src / "contact.npz") - center(SOURCE / key / "contact.npz")
        for k in ("world_transform", "ego", "front"):
            data[k][:3, 3] += shift
    geoms = []
    grids = {}
    for name, (tri, mat) in parts.items():
        cache = HERE / key
        cache.mkdir(exist_ok=True)
        grid, lo, hi = field(tri, cache / (name + "-solid-sdf.npz"))
        grids[name] = (grid, lo, hi)
        geoms.append((tensor(grid)[None, None], tensor(lo), tensor(hi), tensor(mat)))
    byside = {"L": [], "R": []}
    for f in sorted(src.glob("contact*.npz")):
        c = dict(np.load(f))
        side = str(c["side"])[0].upper()
        secondary = "second" in f.name
        mode = "food" if secondary and "heat_the_food" in key else MODES[key]
        part = "food" if mode == "food" else "link1" if secondary else "link0"
        if iterations >= 450 and mode != "food":
            from scipy.ndimage import (
                gaussian_filter1d,
                binary_closing,
                binary_dilation,
                label,
            )

            q = np.load(
                src / ("q-tracked-second.npy" if secondary else "q-tracked.npy")
            )
            smooth_q = gaussian_filter1d(q, 3)
            tt = np.arange(N)
            moving = np.abs(
                smooth_q[np.minimum(tt + 7, N - 1)] - smooth_q[np.maximum(tt - 7, 0)]
            ) > max(0.025 * np.ptp(q), 0.001)
            moving = binary_dilation(
                binary_closing(moving, structure=np.ones(13)), iterations=4
            )
            old_z = np.zeros(N, bool)
            for bb, ee in zip(
                np.atleast_1d(c.get("starts", c["start"])),
                np.atleast_1d(c.get("ends", c["end"])),
            ):
                old_z[int(bb) : int(ee)] = True
            groups, count = label(moving | old_z)
            active = np.isin(groups, np.unique(groups[old_z]))
            edges = np.flatnonzero(
                np.diff(np.r_[False, active, False].astype(int))
            ).reshape(-1, 2)
            c.update(starts=edges[:, 0], ends=edges[:, 1])
        byside[side].append((c, part, mode))
    h = Human()
    report = {}
    contacts = []
    for side, specs in byside.items():
        local, report[side], items = refine(
            h,
            side,
            local,
            data["world_transform"],
            specs,
            parts,
            geoms,
            table,
            (
                iterations
                if specs
                else (180 if iterations >= 180 else min(iterations, 50))
            ),
            grids,
        )
        contacts += items
    data.update(
        local=local, time=raw["published_timestamp_s"], source_frame=raw["frame_index"]
    )
    np.savez_compressed(out / "worker.npz", **data)

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    info = dict(
        ego_focal_mm=json.load(open(SOURCE / key / "retarget.json"))["ego_focal_mm"],
        contacts=contacts,
        frames=N,
        trajectory_sha256=sha(ep / "trajectory.npz"),
        stage_sha256=sha(ep / "replay.usdc"),
    )
    (out / "retarget.json").write_text(json.dumps(info, indent=2))
    (out / "evaluation.json").write_text(
        json.dumps(
            dict(task=key, table_z=table, contacts=contacts, hands=report), indent=2
        )
    )
    print("SOLVED", key, N, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=MODES)
    parser.add_argument("--iterations", type=int, default=145)
    args = parser.parse_args()
    run(args.key, args.iterations)
