"""Jointly refine continuous arm, wrist and digit motion against the registered item surface."""

from extract_mesh import RUN, REG, ROOT, Rig, read, write, Usd, UsdGeom, triangles
from grip import Surface
from joints import logrot, exp
from replan import euler
from polish import restore
from scipy.interpolate import CubicSpline
import torch
import torch.nn.functional as F
import numpy as np
import os, sys, shutil, hashlib
from pathlib import Path

device = "cuda"


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def angles(a, dim):
    v = torch.zeros_like(a)
    one = torch.ones_like(a)
    c = a.cos()
    s = a.sin()
    m = [
        [one, v, v, v, c, -s, v, s, c],
        [c, v, s, v, one, v, -s, v, c],
        [c, -s, v, s, c, v, v, v, one],
    ][dim]
    return torch.stack(m, -1).reshape(*a.shape, 3, 3)


def rodrigues(v):
    a = v.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    x, y, z = v.unbind(-1)
    zero = x * 0
    k = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(-1, 3, 3)
    return (
        torch.eye(3, device=device)
        + k * torch.sinc(a / np.pi)[:, :, None]
        + (k @ k) * (0.5 * torch.sinc(a / (2 * np.pi)) ** 2)[:, :, None]
    )


def choose(k, e, h, d, baseline):
    side = e["side"]
    s = 1 if side == "R" else -1
    b = e["start"]
    end = e["end_exclusive"]
    a = max(0, b - 35)
    zz = min(len(d["local"]), end + 35)
    if os.environ.get("A1_SORT_PASS") in (
        "final",
        "polish",
        "touch",
        "normals",
        "micro",
    ):
        a = max(0, b - 62)
        zz = min(len(d["local"]), end + 60)
    ix = np.arange(a, zz)
    n = len(ix)
    filt = (ix >= b) & (ix < end)
    model = np.load(ROOT / "profiles" / k / (e["object"] + ".npz"))
    inv = np.linalg.inv(model["T"][np.clip(ix, b, end - 1)])
    surface = Surface(model["tri"])
    field = tensor(surface.field)[None, None]
    fieldSize = tensor(surface.field.shape) - 1

    def sdf(p):
        grid = 2 * ((p - tensor(surface.origin)) / (surface.step * fieldSize)) - 1
        return F.grid_sample(
            field, grid.flip(-1)[None, None], align_corners=True, padding_mode="border"
        ).reshape(p.shape[:2])

    loc = d["local"][ix]
    g = h.fk(loc, d["world_transform"])
    names = ["Clavicle", "Upperarm", "Forearm", "Hand"] + [
        f + str(i)
        for f in ["Thumb", "Index", "Mid", "Ring", "Pinky"]
        for i in (1, 2, 3)
    ]
    ids = [h.idx(side + "_" + name) for name in names]
    rel = np.swapaxes(h.rest[ids, :3, :3], 1, 2) @ loc[:, ids, :3, :3]
    cols = [
        euler(rel[:, 0], "XZY")[:, :2],
        logrot(rel[:, 1]),
        euler(rel[:, 2], "XYZ")[:, :2],
        euler(rel[:, 3], "YXZ"),
    ]
    lo = [-10, -24, -155, -155, -155, 3, -81, -45, -21, -41]
    hi = [38, 24, 155, 155, 155, 143, 81, 45, 21, 41]
    for i in range(5):
        j = 4 + 3 * i
        first = euler(rel[:, j], "XYZ")
        cols.extend(
            [
                first if i == 0 else first[:, [0, 2]],
                euler(rel[:, j + 1], "ZYX")[:, :1],
                euler(rel[:, j + 2], "ZYX")[:, :1],
            ]
        )
        bot = np.array([-55, -69, -55, -3, -3] if not i else [-20, -4, -3, -3])
        top = np.array([55, 69, 82, 100, 82] if not i else [20, 94, 100, 82])
        sg = np.array([1, s, s, s, s] if not i else [1, s, s, s])
        lo.extend(np.minimum(bot * sg, top * sg))
        hi.extend(np.maximum(bot * sg, top * sg))
    q0 = tensor(np.column_stack(cols))
    lo = tensor(np.deg2rad(lo))
    hi = tensor(np.deg2rad(hi))
    knots = np.unique(
        np.r_[
            np.arange(0, n, 2 if os.environ.get("A1_SORT_PASS") == "touch" else 4),
            n - 1,
        ]
    )
    B = tensor(
        CubicSpline(knots, np.eye(len(knots)), axis=0, bc_type="natural")(np.arange(n))
    )
    blend = tensor(
        np.minimum(1, np.minimum(np.arange(n) / 25, np.arange(n)[::-1] / 25)).clip(0, 1)
    )[:, None]
    blend = blend**2 * (3 - 2 * blend)
    if os.environ.get("A1_SORT_PASS") == "touch":
        audit = read(ROOT / "final" / k / "clearance.json")["after"]
        event = audit[e["object"]]
        bad = [x["peak_frame"] for x in event.values() if x["peak_mm"] > 2.6]
        if audit[side]["table_depth_mm"] > 2.6 and a <= audit[side]["frame"] < zz:
            bad.append(audit[side]["frame"])
        wrist = g[:, h.idx(side + "_Hand"), :3, :3]
        step = np.rad2deg(
            np.linalg.norm(logrot(wrist[:-1].transpose(0, 2, 1) @ wrist[1:]), axis=1)
        )
        bad += ix[:-1][step > 6.65].tolist()
        if not bad:
            return
        dist = np.min(abs(ix[:, None] - np.array(bad)[None]), axis=1)
        blend = blend * tensor(np.clip((38 - dist) / 20, 0, 1))[:, None]
    hot = os.environ.get("A1_SORT_HOTSPOTS")
    active_frames = np.ones(n, bool)
    if hot:
        centers = np.array([int(v) for v in hot.split(",")])
        distance = np.abs(ix[:, None] - centers).min(1)
        active_frames = distance <= 16
        blend = blend * tensor(np.clip((28 - distance) / 12, 0, 1))[:, None]
    qadd = torch.zeros(len(knots), q0.shape[1], device=device, requires_grad=True)
    mats_tensor = tensor(loc[:, :, :3, :3])
    links = tensor(loc[:, :, :3, 3])
    rest = tensor(h.rest[:, :3, :3])

    def rotations(q):
        mats = [
            angles(q[:, 0], 0) @ angles(q[:, 1], 2),
            rodrigues(q[:, 2:5]),
            angles(q[:, 5], 0) @ angles(q[:, 6], 1),
            angles(q[:, 7], 1) @ angles(q[:, 8], 0) @ angles(q[:, 9], 2),
        ]
        i = 10
        for f in range(5):
            base = angles(q[:, i], 0)
            i += 1
            if f == 0:
                base = base @ angles(q[:, i], 1)
                i += 1
            mats.extend(
                [
                    base @ angles(q[:, i], 2),
                    angles(q[:, i + 1], 2),
                    angles(q[:, i + 2], 2),
                ]
            )
            i += 3
        return torch.stack(mats, 1)

    mesh = np.load(RUN / "a1-joint-replan" / ("skin-" + side + ".npz"))
    dom = mesh["dom"]
    sampling = np.random.default_rng(815)
    # Broad skin coverage, including wrist/palm. Repeat the solve with fresh densely sampled witnesses.
    mode = os.environ.get("A1_SORT_PASS", "initial")
    dense = mode != "initial"
    keep = np.sort(
        np.concatenate(
            [
                sampling.choice(
                    np.where(dom == u)[0],
                    min(70, len(np.where(dom == u)[0])),
                    replace=False,
                )
                for u in np.unique(dom)
            ]
        )
    )
    if dense:
        keep = np.arange(len(dom))
    skin_ids = mesh["ids"][keep]
    weights = mesh["weight"][keep]
    offsets = mesh["offset"][keep]
    used = sorted(set(int(j) for j in skin_ids[weights > 0]))
    mapj = {j: i for i, j in enumerate(used)}
    linear = np.zeros((len(used), 4, len(keep)), np.float32)
    for v in range(len(keep)):
        for j, w, p in zip(skin_ids[v], weights[v], offsets[v]):
            if w:
                linear[mapj[int(j)], :, v] += np.r_[p, 1] * w
    lin = tensor(linear.reshape(-1, len(keep)))
    has = {j: i for i, j in enumerate(ids)}
    parent = h.parents[ids[0]]
    chain = set(used) | set(ids)
    for j in list(chain):
        while j != parent and j >= 0:
            chain.add(j)
            j = int(h.parents[j])
    chain.discard(parent)
    chain = sorted(chain)
    parentmat = tensor(inv @ g[:, parent])
    if mode == "normals":
        from contact_bands import align

        e["targets_object_m"] = align(
            surface, np.array(e["targets_object_m"]), model["axes"][:, 0]
        ).tolist()
        gradients = tensor(np.array(np.gradient(surface.field, surface.step)))[None]
    if hot:
        gradients = tensor(np.array(np.gradient(surface.field, surface.step)))[None]
    targets = tensor(e["targets_object_m"])
    groups = [
        np.flatnonzero(dom[keep] == h.idx(side + "_" + f + "3"))
        for f in ["Thumb", "Index", "Mid", "Ring", "Pinky"]
    ]
    hold = tensor(np.flatnonzero(filt)).long()
    actual_inv = np.linalg.inv(model["T"][ix])
    relative = tensor(actual_inv @ np.linalg.inv(inv))
    scale = tensor(np.ptp(surface.vertices, axis=0))

    def compute(q):
        rot = rotations(q)
        G = {parent: (parentmat[:, :3, :3], parentmat[:, :3, 3])}
        for j in chain:
            u = h.parents[j]
            r, p = G[u]
            local = rest[j] @ rot[:, has[j]] if j in has else mats_tensor[:, j]
            G[j] = (r @ local, p + (r @ links[:, j, :, None])[:, :, 0])
        maps = torch.stack(
            [torch.cat([G[j][0], G[j][1][:, :, None]], 2) for j in used], 2
        )
        pts = (maps.reshape(n, 3, -1) @ lin).transpose(1, 2)
        return pts, rot, G[ids[3]]

    cfg = read(ROOT / "seed" / k / "config.json")
    stage_usd = Usd.Stage.Open(cfg["source_scene"])
    table = stage_usd.GetPrimAtPath("/World/table")
    xf = np.asarray(UsdGeom.Xformable(table).ComputeLocalToWorldTransform(0)).T
    table_points = triangles(table).reshape(-1, 3) @ xf[:3, :3].T + xf[:3, 3]
    from scipy.spatial import ConvexHull

    tmin = tensor(table_points.min(0))
    tmax = tensor(table_points.max(0))
    top = table_points[table_points[:, 2] > table_points[:, 2].max() - 0.004]
    tableplanes = tensor(ConvexHull(top[:, :2]).equations)
    world = tensor(np.linalg.inv(inv))
    if mode == "micro":
        with torch.no_grad():
            original_pts = compute(q0)[0].detach()
            if os.environ.get("A1_SORT_TRACE"):
                from contact import skin_points

                truth = skin_points(RUN, side, g[::20], keep)
                truth = (
                    truth @ inv[::20, :3, :3].transpose(0, 2, 1)
                    + inv[::20, None, :3, 3]
                )
                print(
                    "FK skin discrepancy mm",
                    float(
                        (original_pts[::20] - tensor(truth)).abs().max().item() * 1000
                    ),
                    flush=True,
                )
    opt = torch.optim.Adam(
        [qadd], lr=0.0016 if mode == "micro" else 0.005 if dense else 0.014
    )
    stage = os.environ.get("A1_SORT_PASS", "initial")
    iterations = int(os.environ.get("A1_SORT_ITER", "380"))
    for it in range(iterations):
        opt.zero_grad(set_to_none=True)
        q = torch.clamp(q0 + (B @ qadd) * blend, lo, hi)
        p, rot, (rr, pp) = compute(q)
        pts = p[hold]
        dist = sdf(pts)
        depth = F.relu((0.00165 if dense else 0.0006) - dist) * 1000
        # A watertight exterior requires both sparse worst-case and distributed penalties.
        loss = (
            depth.topk(8, dim=1).values.square().mean() * 0.54
            + depth.amax(1).square().mean() * 0.20
        )
        if dense:
            tail = depth.amax(1).topk(max(1, len(hold) // 12)).values
            loss = (
                depth.topk(12, dim=1).values.square().mean() * 1.3
                + tail.square().mean() * 0.9
            )
            pworld = p @ world[:, :3, :3].transpose(1, 2) + world[:, None, :3, 3]
            xy = -(pworld[:, :, :2] @ tableplanes[:, :2].T + tableplanes[:, 2]).amax(-1)
            tabledepth = (
                F.relu(torch.minimum(xy, tmax[2] + 0.0005 - pworld[:, :, 2])) * 1000
            )
            loss += tabledepth.amax(1).square().mean() * 0.8
        contact = 0.0
        centroids = []
        pn = []
        for j, group in enumerate(groups):
            pd = pts[:, group]
            ds = dist[:, group]
            delta = ((pd - targets[j]) * 1000).square().sum(-1)
            w = torch.softmax(-delta / 45.0 - (ds * 1000).square() / 9.0, dim=1)
            center = (w[:, :, None] * pd).sum(1)
            centroids.append(center)
            if mode == "normals":
                grid = (
                    2 * ((pd - tensor(surface.origin)) / (surface.step * fieldSize)) - 1
                ).flip(-1)[None, None]
                normals = F.grid_sample(
                    gradients, grid, align_corners=True, padding_mode="border"
                )[0, :, 0].permute(1, 2, 0)
                pn.append(F.normalize((w[:, :, None] * normals).sum(1), dim=1))
            band = ((center - targets[j]) * 1000).norm(dim=1)
            gap = ((ds * 1000 - (1.7 if dense else 0.65)) * w).sum(1)
            contact += (
                gap.square().mean() * 0.7
                + F.relu(band - 10).square().mean() * 0.19
                + band.square().mean() * 0.006
            ) * (1.4 if j < 3 else 0.42)
        if mode in ("bounded", "final", "polish", "touch", "normals", "micro"):
            # Respect speed and half-second angular excursions inside the solve. A post-pass alone can separate the fingers.
            for lag, ci in ((1, 1), (15, 2)):
                delta = (
                    (rot[lag:] - rot[:-lag])
                    .square()
                    .sum((-1, -2))
                    .clamp_min(1e-10)
                    .sqrt()
                )
                dist_deg = (
                    torch.asin((delta / (2 * np.sqrt(2))).clamp(max=0.999))
                    * 360
                    / np.pi
                )
                excess = F.relu(dist_deg - tensor(h.cap[ids, ci]) * 0.93)
                loss += (
                    excess.square().mean() * 5 + excess.amax(1).square().mean() * 1.6
                )
            cap = tensor(h.cap[ids, 0])
            mag = (
                (rot - torch.eye(3, device=device))
                .square()
                .sum((-1, -2))
                .clamp_min(1e-10)
                .sqrt()
            )
            loss += (
                F.relu(
                    torch.asin((mag / (2 * np.sqrt(2))).clamp(max=0.999)) * 360 / np.pi
                    - cap
                    + 0.4
                )
                .square()
                .mean()
                * 2
            )
            loss += depth.amax(1).topk(4).values.square().mean() * 1.4
        if mode in ("final", "polish", "touch", "normals", "micro"):
            actual = p @ relative[:, :3, :3].transpose(1, 2) + relative[:, None, :3, 3]
            all_depth = F.relu(0.0016 - sdf(actual)) * 1000
            loss += (
                all_depth.amax(1).square().mean() * 1.0
                + all_depth.amax(1).topk(max(2, n // 28)).values.square().mean() * 0.9
            )
            # Accelerations and return to the standby posture also matter on the way in and out.
        loss += contact * (
            3.5
            if mode in ("polish", "touch", "normals", "micro")
            else 2.8 if mode == "final" else 1
        )
        wrist = (world[:, :3, :3] @ pp[:, :, None])[:, :, 0] + world[:, :3, 3]
        wrist_acc = torch.diff(wrist, n=2, dim=0) * 1000
        loss += 0.27 * wrist_acc.square().mean()
        if mode in ("polish", "touch", "normals", "micro"):
            worldrot = world[:, :3, :3] @ rr
            for lag, cap in [(1, 5.6), (15, 60.0)]:
                change = (
                    (worldrot[lag:] - worldrot[:-lag])
                    .square()
                    .sum((-1, -2))
                    .clamp_min(1e-12)
                    .sqrt()
                )
                dr = F.relu(
                    torch.asin((change / (2 * np.sqrt(2))).clamp(max=0.999))
                    * 360
                    / np.pi
                    - cap
                )
                loss += dr.square().mean() * 4 + dr.topk(3).values.square().mean() * 4
            loss += wrist_acc.square().mean() * 0.45

        # Constant object-frame contact sites prevent grasp jitter while leaving the wrist redundancy free.
        if mode == "normals":
            thumb = pn[0]
            fingers = torch.stack(pn[1:], 1)
            ray = F.normalize(
                centroids[0][:, None] - torch.stack(centroids[1:], 1), dim=-1
            )
            cone = (
                F.relu((thumb[:, None] * fingers).sum(-1) + 0.53).square()
                + F.relu(0.40 - (thumb[:, None] * ray).sum(-1)).square()
                + F.relu(0.40 + (fingers * ray).sum(-1)).square()
            )
            loss += cone.topk(2, largest=False).values.mean() * 130 + cone.mean() * 12
        sites = torch.stack(centroids, 1)
        slip = torch.diff(sites, dim=0) * 1000
        loss += slip.square().mean() * 0.47
        Q = q * 180 / np.pi
        vel = torch.diff(Q, dim=0)
        acc = torch.diff(vel, dim=0)
        loss += (
            acc.square().mean() * 0.7
            + vel.square().mean() * 0.065
            + F.relu(vel.abs() - 3.3).square().mean() * 4
            + (q - q0).square().mean() * 1.3
        )
        shoulder = q[:, 2:5]
        angle = shoulder.norm(dim=1)
        bone = tensor(h.rest[ids[2], :3, 3])
        bone = F.normalize(bone, dim=0)
        twist = 2 * torch.atan2(
            (shoulder @ bone) * torch.sinc(angle / (2 * np.pi)) * 0.5,
            torch.cos(angle / 2),
        )
        loss += F.relu(twist.abs() * 180 / np.pi - 88).square().mean() * 2
        loss += F.relu(angle * 180 / np.pi - 153).square().mean() * 2
        if mode == "touch":
            loss += all_depth.amax(1).topk(2).values.square().mean() * 8
            loss += tabledepth.amax(1).topk(2).values.square().mean() * 4
        if mode == "micro":
            # Minimum-change clearance projections. Once a constraint has margin it stops pulling the hand.
            # This keeps the already-opposed grip and adjacent reachable poses intact.
            disp = (p - original_pts) * 1000
            depth = F.relu(-sdf(actual) * 1000 + 1).amax(1)
            table = F.relu(tabledepth.amax(1) - 0.5)
            dgaps = []
            for j, group in enumerate(groups):
                local = pts[:, group]
                gap = (dist[:, group] * 1000 - 1).abs()
                gap = gap + F.relu((local - targets[j]).norm(dim=-1) * 1000 - 15) * 0.8
                dgaps.append(gap.topk(3, largest=False).values.mean(-1))
            dg = torch.stack(dgaps, 1)
            miss = (
                F.relu(dg[:, 0] - 2.0).square()
                + F.relu(dg[:, 1:].topk(2, largest=False).values[:, 1] - 2.0).square()
            )
            if hot:
                depth = depth[active_frames]
                table = table[active_frames]
                miss = miss[active_frames[filt]]
            loss = (
                depth.topk(min(4, len(depth))).values.square().mean() * 3
                + table.topk(min(4, len(table))).values.square().mean() * 3
            )
            if len(miss):
                loss += miss.topk(min(5, len(miss))).values.mean() * 0.75
            if hot and active_frames[filt].any():
                sub = pts[active_frames[filt]]
                candidates = []
                for j, group in enumerate(groups):
                    pd = sub[:, group]
                    ds = dist[active_frames[filt]][:, group] * 1000
                    grid = (
                        2 * ((pd - tensor(surface.origin)) / (surface.step * fieldSize))
                        - 1
                    ).flip(-1)[None, None]
                    normal = F.normalize(
                        F.grid_sample(
                            gradients, grid, align_corners=True, padding_mode="border"
                        )[0, :, 0].permute(1, 2, 0),
                        dim=-1,
                    )
                    band = (pd - targets[j]).norm(dim=-1) * 1000
                    gap = F.relu(ds.abs() - 2.7) + F.relu(band - 16)
                    target_direction = F.normalize(
                        targets[j] - (targets[1:3].mean(0) if j == 0 else targets[0]),
                        dim=0,
                    )
                    rank = (
                        gap
                        + F.relu(0.45 - (normal * target_direction).sum(-1)) * 5
                        + 0.02 * ds.abs()
                    )
                    idx = rank.topk(20, largest=False).indices
                    candidates.append(
                        (
                            pd.gather(1, idx[:, :, None].expand(-1, -1, 3)),
                            normal.gather(1, idx[:, :, None].expand(-1, -1, 3)),
                            gap.gather(1, idx),
                        )
                    )
                pt, nt, gt = candidates[0]
                choices = []
                for pf, nf, gf in candidates[1:]:
                    ray = F.normalize(pt[:, :, None] - pf[:, None], dim=-1)
                    cone = (
                        F.relu((nt[:, :, None] * nf[:, None]).sum(-1) + 0.48)
                        + F.relu(0.32 - (nt[:, :, None] * ray).sum(-1))
                        + F.relu(0.32 + (nf[:, None] * ray).sum(-1))
                    )
                    score = gt[:, :, None] + gf[:, None] + cone * 10
                    choices.append(
                        score.flatten(1).topk(2, largest=False).values.mean(1)
                    )
                best = torch.stack(choices, 1).amin(1)
                loss += best.topk(min(6, len(best))).values.square().mean() * 3

            loss += (
                disp.square().mean() * 0.06
                + torch.diff(disp, n=2, dim=0).square().mean() * 0.35
            )
            for lag, ci in [(1, 1), (15, 2)]:
                delta = (
                    (rot[lag:] - rot[:-lag])
                    .square()
                    .sum((-1, -2))
                    .clamp_min(1e-10)
                    .sqrt()
                )
                angle = (
                    torch.asin((delta / (2 * np.sqrt(2))).clamp(max=0.999))
                    * 360
                    / np.pi
                )
                excess = F.relu(angle - tensor(h.cap[ids, ci]) * 0.972)
                loss += excess.flatten().topk(10).values.square().mean() * 10
            worldrot = world[:, :3, :3] @ rr
            delta = (
                (worldrot[1:] - worldrot[:-1])
                .square()
                .sum((-1, -2))
                .clamp_min(1e-10)
                .sqrt()
            )
            excess = F.relu(
                torch.asin((delta / (2 * np.sqrt(2))).clamp(max=0.999)) * 360 / np.pi
                - 6.3
            )
            loss += excess.topk(4).values.square().mean() * 4
            if it == 0 and os.environ.get("A1_SORT_TRACE"):
                print(
                    "depth table contact wrist",
                    *(v.max().item() for v in (depth, table, miss, excess)),
                    flush=True
                )
        loss.backward()
        torch.nn.utils.clip_grad_norm_([qadd], 150.0)
        opt.step()
        if it in (int(0.60 * iterations), int(0.85 * iterations)):
            opt.param_groups[0]["lr"] *= 0.45
    with torch.no_grad():
        q = torch.clamp(q0 + (B @ qadd) * blend, lo, hi)
        result = (rest[ids] @ rotations(q)).cpu().numpy()
    for i, j in enumerate(ids):
        d["local"][ix, j, :3, :3] = result[:, i]
    print(k, e["object"], round(loss.item(), 2), flush=True)


def process(k):
    root = ROOT / "final" / k
    p = root / "worker.npz"
    base = root / "initial.npz"
    if not base.exists():
        shutil.copyfile(p, base)
    mode = os.environ.get("A1_SORT_PASS", "initial")
    dense = mode != "initial"
    start = root / (
        {
            "dense": "pass1.npz",
            "bounded": "pass2.npz",
            "final": "pass3.npz",
            "polish": "pass4.npz",
            "touch": "pass5.npz",
            "normals": "pass6.npz",
            "micro": "pre-micro.npz",
        }.get(mode, "initial.npz")
    )
    if dense and not start.exists():
        shutil.copyfile(p, start)
    if os.environ.get("A1_SORT_INPUT"):
        start = Path(os.environ["A1_SORT_INPUT"])
    d = dict(np.load(start))
    h = Rig(RUN)
    r = read(root / "recipe.json")
    if mode == "final":
        from idle_pose import standby

        d = standby(k, d, r["events"])
    for e in r["events"]:
        if mode == "normals" and e["side"] != "R":
            continue
        if mode == "bounded":
            old = read(root / "audit.json")[e["object"]][1]
            if (
                old["peak_penetration_mm"] < 2.85
                and old["opposed_thumb_two_fingers"] >= 0.96
            ):
                continue
        if (
            mode == "bounded"
            and k.endswith("1l2r")
            and e["object"] == "pick_object_right2"
        ):
            # This long bottle offers another body band. Use the recorded wrist to choose an accessible cross-section.
            native = np.load(ROOT / "seed" / k / "worker.npz")
            gg = h.fk(native["local"], native["world_transform"])
            from contact import skin_points

            m = np.load(ROOT / "profiles" / k / (e["object"] + ".npz"))
            b = e["start"]
            end = e["end_exclusive"]
            iv = np.linalg.inv(m["T"][b:end])
            pads = (
                skin_points(RUN, e["side"], gg[b:end])
                @ iv[:, :3, :3].transpose(0, 2, 1)
                + iv[:, None, :3, 3]
            )
            ax = m["axes"][:, 0]
            cen = m["center"]
            w = pads.mean(0)
            line = w[0] - w[1:].mean(0)
            line -= ax * (line @ ax)
            line /= np.linalg.norm(line)
            vertices = m["tri"].reshape(-1, 3) - cen
            along = np.clip((w.mean(0) - cen) @ ax, -0.045, 0.045)
            sign = np.sign((w[4] - w[1]) @ ax) or 1.0
            tar = []
            for j, slot in enumerate([-0.4, -1.4, -0.45, 0.5, 1.45]):
                ray = line if j == 0 else -line
                want = ax * (along + slot * 0.014 * sign) + ray * 0.034
                tar.append(
                    (
                        cen
                        + vertices[np.argmin(np.linalg.norm(vertices - want, axis=1))]
                    ).tolist()
                )
            e["targets_object_m"] = tar
            e["band_selection"] = "accessible barrel cross-section from recorded wrist"
            ids = [j for j, x in enumerate(h.names) if x.startswith("R_")]
            sl = slice(b - 35, end + 35)
            for j in ids:
                d["local"][sl, j] = native["local"][sl, j]
        if (
            mode == "final"
            and k.endswith("1l2r")
            and e["object"] == "pick_object_right2"
        ):
            # Shift thumb contact up the true barrel, retaining the opposite four-finger band.
            from contact import skin_points

            m = np.load(ROOT / "profiles" / k / (e["object"] + ".npz"))
            gg = h.fk(d["local"], d["world_transform"])
            b = e["start"]
            end = e["end_exclusive"]
            iv = np.linalg.inv(m["T"][b:end])
            pad = skin_points(RUN, "R", gg[b:end])[:, 0]
            pad_local = (iv[:, :3, :3] @ pad[:, :, None])[:, :, 0] + iv[:, :3, 3]
            surf = Surface(m["tri"])
            sites = np.array(e["targets_object_m"])
            sites[0] = surf.closest(np.median(pad_local, axis=0)[None])[0]
            e["targets_object_m"] = sites.tolist()
        choose(k, e, h, d, start)
    np.savez_compressed(root / "unprojected.npz", **d)
    for side in "LR":
        ids = {
            h.idx(side + "_" + name)
            for name in ["Clavicle", "Upperarm", "Forearm", "Hand"]
            + [
                f + str(i)
                for f in ["Thumb", "Index", "Mid", "Ring", "Pinky"]
                for i in [1, 2, 3]
            ]
        }
        restore(h, d["local"], side, ids)
    np.savez_compressed(p, **d)
    r["motion_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    r["dense_skin_refit"] = "refit.py"
    write(root / "recipe.json", r)
    for m in (ROOT / "review").glob("*/" + k + "/input.json"):
        z = read(m)
        z["worker_sha256"] = r["motion_sha256"]
        write(m, z)


if __name__ == "__main__":
    process(sys.argv[1])
