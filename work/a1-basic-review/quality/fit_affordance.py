"""Opt-in part-aware refit of one recorded grasp; writes private, versioned candidates."""

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import PchipInterpolator
from scipy.spatial import ConvexHull
from affordance import choose_targets
from fit import (
    HERE,
    LAYOUT,
    RUN,
    Human,
    ArmSkin,
    object_data,
    table_distance,
    events,
    interval,
    read,
    write,
    tensor,
    project_params,
    sdf,
)
from cup_search import export_probe


def passive_scene(key, name, fit, T, tri, b, e, intent):
    if intent == "hang_cup":
        original = dict(
            np.load(RUN / "a1-hoi-refinement/three-task/cup-feedback/probe.npz")
        )
        ref = HERE / "hang_the_cup_on_rack_left_arm" / "objects"
        objects = HERE / key / "objects"
        fixtures = [d for d in objects.iterdir() if d.name != name]
        if len(fixtures) != 1:
            raise ValueError("Unverified rack asset")
        rack = fixtures[0]
        for obj, canonical in [
            (objects / name, "oo3d_object1"),
            (rack, "oo3d_object2"),
        ]:
            a = np.load(obj / "tri.npz")["tri"]
            reference = np.load(ref / canonical / "tri.npz")["tri"]
            if a.shape != reference.shape or not np.allclose(
                a, reference, atol=1e-5, rtol=0
            ):
                raise ValueError("Collision hulls need verification for this asset")
        fixture = np.load(rack / "field.npz")["T"]
        if np.max(abs(fixture - fixture[0])) > 0.005:
            raise ValueError("Moving rack needs dynamic fixture validation")
        return {
            **{
                k: v
                for k, v in original.items()
                if k.startswith(("obj_", "rack_")) or k == "mass"
            },
            "T": T,
            "b": b,
            "e": e,
            "rack_T": fixture[0],
            "table_corners": np.asarray(fit["table_corners"]),
        }
    if intent != "pour_bottle":
        raise ValueError("This fixture requires its own passive scene")
    from pxr import Usd

    stage = Usd.Stage.Open(fit["source"])
    body = stage.GetPrimAtPath("/World/" + name)
    masses = [
        node.GetAttribute("physics:mass").Get()
        for node in Usd.PrimRange(body, Usd.TraverseInstanceProxies())
        if node.GetAttribute("physics:mass")
        and node.GetAttribute("physics:mass").HasAuthoredValueOpinion()
    ]
    if len(masses) != 1 or masses[0] <= 0:
        raise ValueError("Object needs an identified authored mass")
    z = dict(
        T=T,
        b=b,
        e=e,
        table_corners=np.asarray(fit["table_corners"]),
        mass=float(masses[0]),
    )
    # Cross-sectional convex pieces preserve the bottle shoulder and narrow neck.
    from affordance import surface_samples

    x, _ = surface_samples(tri)
    height = x @ T[0, 2, :3]
    for j, idx in enumerate(np.array_split(height.argsort(), 12)):
        points = x[idx]
        z["obj_" + str(j)] = points[ConvexHull(points).vertices]
    # Include the stationary receiving vessel as an obstacle. Preserve its cavity
    # via angular sectors, since one convex hull would fill the entire glass.
    obj = HERE / key / "objects"
    for other in obj.iterdir():
        if other.name == name:
            continue
        geom = np.load(other / "tri.npz")["tri"]
        poses = np.load(other / "field.npz")["T"]
        if np.linalg.norm(poses[:, :3, 3] - poses[0, :3, 3], axis=1).max() > 0.003:
            raise ValueError("Moving fixture")
        if "rack_T" in z:
            raise ValueError("Multiple fixture frames are unsupported")
        z["rack_T"] = poses[0]
        pts, _ = surface_samples(geom)
        up = poses[0, 2, :3]
        v = pts - np.median(pts, 0)
        side = np.cross(up, np.eye(3)[np.argmin(abs(up))])
        side /= np.linalg.norm(side)
        phi = np.arctan2(v @ np.cross(up, side), v @ side)
        bins = np.floor((phi + np.pi) * 16 / (2 * np.pi))
        for j in np.unique(bins):
            points = pts[bins == j]
            if len(points) > 5:
                z["rack_" + str(int(j))] = points[ConvexHull(points).vertices]
    return z


def fit_candidate(key, name, side, intent, variation, iterations, phased=False):
    path = HERE / key
    fit = read(LAYOUT / key / "fit.json")
    h = Human()
    seed = dict(np.load(path / "worker.npz"))
    intervals = [interval(x) for x in events(fit, side) if x["object"] == name]
    if len(intervals) != 1:
        raise ValueError("Select an episode with one continuous grasp window")
    b, e = intervals[0]
    n = len(seed["time"])
    out = (
        path
        / "affordance"
        / (f"{intent}-{side}-{variation}" + ("-approach" if phased else ""))
    )
    out.mkdir(parents=True, exist_ok=True)
    a = ArmSkin(h, side, seed["local"], seed["world_transform"], True)
    shapes = object_data(key)
    tri = np.load(path / "objects" / name / "tri.npz")["tri"]
    field, lo, hi, mats = shapes[name]
    T = mats.cpu().numpy()
    pads, _ = a.vertices(coef=a.coeff[:, :5])
    old = pads.cpu().numpy()
    local_pads = (old[b:e] - T[b:e, None, :3, 3]) @ T[b:e, :3, :3]
    target, digits, info = choose_targets(
        tri, T[0, 2, :3], np.median(local_pads, axis=0), intent, variation
    )
    if phased and intent == "hang_cup":
        # A peg that approaches the handle rules out both pads and finger thickness.
        from scipy.spatial import cKDTree
        from affordance import surface_samples

        distances = []
        for fixture in shapes.keys() - {name}:
            rpoints, _ = surface_samples(
                np.load(path / "objects" / fixture / "tri.npz")["tri"], 30000
            )
            tree = cKDTree(rpoints)
            R = shapes[fixture][3].cpu().numpy()
            for j in range(max(b, e - 55), e, 3):
                world = target @ T[j, :3, :3].T + T[j, :3, 3]
                distances.extend(tree.query((world - R[j, :3, 3]) @ R[j, :3, :3])[0])
        if distances:
            min_gap = float(np.min(distances))
            info["rack_gap_mm"] = min_gap * 1000
            if min_gap < 0.012 or variation == 2:
                target, digits, body = choose_targets(
                    tri,
                    T[0, 2, :3],
                    np.median(local_pads, axis=0),
                    "carry_body",
                    variation,
                )
                info = {
                    **body,
                    "handle_gap_mm": 1000 * min_gap,
                    "intent": "leave the handle available for the rack",
                }
    write(
        out / "targets.json",
        {**info, "digits": digits, "points_object_m": target.tolist(), "hold": [b, e]},
    )
    time = np.arange(n)
    from cup_search import ease

    w = ease((time - b + 22) / 22) * ease((e + 16 - time) / 16)
    start = max(0, b - (60 if phased else 32))
    stop = min(n - 1, e + 26)
    grid = np.unique(np.r_[np.arange(start, stop, 4), start, b, e - 1, stop])
    ids = torch.tensor(grid, device=mats.device)
    alpha = tensor(w[grid])
    ref = project_params(a.params())
    q = ref[ids].clone().requires_grad_(True)
    rng = np.random.default_rng(632)
    take = np.r_[
        np.arange(5),
        rng.choice(np.arange(5, a.count), min(550, a.count - 5), False),
        rng.choice(
            np.arange(a.count, len(a.dom)), min(100, len(a.dom) - a.count), False
        ),
    ]
    coeff = a.coeff[:, take].contiguous()
    palm = np.isin(a.dom[take], h.idx(side + "_Hand"))
    goals = (tensor(target)[None] @ mats[ids, :3, :3].transpose(1, 2)) + mats[
        ids, None, :3, 3
    ]
    closed = alpha
    if phased:
        eye3 = torch.eye(3, device=mats.device)
        identity = torch.eye(4, device=mats.device)[None]
        sample = tensor(target)[None]
        normal = torch.stack(
            [
                (
                    sdf(sample + 0.001 * d, (field, lo, hi, identity))
                    - sdf(sample - 0.001 * d, (field, lo, hi, identity))
                )[0]
                for d in eye3
            ],
            1,
        )
        normal = F.normalize(normal, dim=1)
        closed = tensor(ease((grid - b + 17) / 15) * ease((e + 7 - grid) / 7))
        reach = tensor(ease((grid - b + 52) / 27) * ease((e + 25 - grid) / 15))
        opening = 0.014 if info["family"] == "handle" else 0.024
        surface_goal = (
            sample
            + (opening * (1 - closed) - 0.0015 * closed)[:, None, None] * normal[None]
        )
        goals = (surface_goal @ mats[ids, :3, :3].transpose(1, 2)) + mats[
            ids, None, :3, 3
        ]
        alpha = reach
    dt = tensor(np.diff(grid))[:, None]
    opt = torch.optim.Adam([q], lr=0.024)
    before, _ = a.vertices(ids, coef=coeff)
    for it in range(iterations):
        if it in (int(iterations * 0.6), int(iterations * 0.85)):
            opt.param_groups[0]["lr"] *= 0.45
        pp = project_params(q)
        v, g = a.vertices(ids, pp, coeff)
        loss = (alpha * ((v[:, digits] - goals) ** 2).sum(2).mean(1)).mean() * 260
        for other, (d, l, higher, M) in shapes.items():
            gap = sdf(v, (d, l, higher, M[ids]))
            margin = 0.005 - closed[:, None] * 0.0065 if other == name else 0.003
            pen = F.relu(margin - gap)
            loss += (350 if phased else 110) * pen.amax(
                1
            ).square().mean() + 25 * pen.square().mean()
            if other == name and info["family"] == "body_wrap" and palm.any():
                palm_gap = (
                    gap[:, palm].topk(min(4, int(palm.sum())), largest=False).values
                )
                loss += 22 * (closed * palm_gap.square().mean(1)).mean()
        loss += 85 * F.relu(0.003 - table_distance(v, fit)).amax(1).square().mean()
        loss += (
            12
            * ((1 - alpha) * (v[:, :5] - before[:, :5]).square().sum(2).mean(1)).mean()
        )
        delta = pp - ref[ids]
        vel = (delta[1:] - delta[:-1]) / dt
        loss += (
            0.00013 * delta.square().mean()
            + 0.065 * vel.square().mean()
            + 0.09 * torch.diff(vel, dim=0).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            q.copy_(project_params(q))
    # Blend corrections only in the approach/hold/release window.
    full = ref.clone()
    frames = np.arange(start, stop + 1)
    change = PchipInterpolator(grid, (q.detach() - ref[ids]).cpu().numpy(), axis=0)(
        frames
    )
    fade = ease((frames - start) / 8) * ease((stop - frames) / 8)
    full[frames] += tensor(change * fade[:, None])
    local = seed["local"].copy()
    local[start + 1 : stop, a.js, :3, :3] = (
        a.rotations(project_params(full[start + 1 : stop])).cpu().numpy()
    )
    result = {**seed, "local": local}
    np.savez_compressed(out / "worker.npz", **result)
    post = ArmSkin(h, side, local, seed["world_transform"], True)
    hand, _ = post.vertices(coef=post.coeff[:, :5])
    ob = (hand.cpu().numpy()[b:e] - T[b:e, None, :3, 3]) @ T[b:e, :3, :3]
    err = lambda p: float(
        np.median(np.linalg.norm(p[:, digits] - target, axis=2)) * 1000
    )
    write(
        out / "fit.json",
        {
            **info,
            "median_target_error_mm_before": err(local_pads),
            "median_target_error_mm_after": err(ob),
            "input_worker": str(path / "worker.npz"),
        },
    )
    print(key, info, err(local_pads), err(ob), flush=True)
    z = passive_scene(key, name, fit, T, tri, b, e, intent)
    export_probe(z, h, result, None, out / "probe.npz", side=side)
    if variation == 0:
        export_probe(z, h, seed, None, out / "baseline.npz", side=side)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key")
    p.add_argument("object", nargs="?")
    p.add_argument("side", nargs="?", choices=["L", "R"])
    p.add_argument("intent", nargs="?", choices=["pour_bottle", "hang_cup"])
    p.add_argument("--variation", type=int, default=0)
    p.add_argument("--iterations", type=int, default=190)
    p.add_argument("--phased", action="store_true")
    c = p.parse_args()
    if not any((c.object, c.side, c.intent)):
        family = c.key.removesuffix("_left_arm").removesuffix("_right_arm")
        intent = {"pour_Baijiu": "pour_bottle", "hang_the_cup_on_rack": "hang_cup"}.get(
            family
        )
        if intent is None:
            p.error("No validated task-to-intent mapping for " + c.key)
        fit = read(LAYOUT / c.key / "fit.json")
        for side in ("L", "R"):
            for obj in sorted({ev["object"] for ev in events(fit, side)}):
                fit_candidate(c.key, obj, side, intent, c.variation, c.iterations, True)
    elif all((c.object, c.side, c.intent)):
        fit_candidate(
            c.key, c.object, c.side, c.intent, c.variation, c.iterations, c.phased
        )
    else:
        p.error("Supply either a task alone, or a task, object, hand and intent")
