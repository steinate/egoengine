"""Constrained Worker trajectory refit. Work outputs are private until external checks pass."""

from quality import *
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from grasp_parts import select_surface
from scene_contacts import surface
from solve_hoi import sdf
from pxr import Usd, UsdGeom
import argparse
import torch.nn.functional as F


def events(fit, side):
    c = read(Path(fit["source_worker"]).parent / "retarget.json")["contacts"]
    if isinstance(c, dict):
        return c[side]
    return [x for x in c if x["side"] == side]


def interval(x):
    return (
        int(x.get("begin", x.get("start"))),
        int(x.get("end", x.get("end_exclusive"))),
    )


def wide_surface(tri, old):
    xyz, n = surface(tri, 40000)
    seed = (old[0] + old[1]) / 2
    rank = np.argsort(np.linalg.norm(xyz - seed, axis=1))
    nearest = np.unique(np.r_[rank[:1800:4], rank[1800:10000:16], rank[10000::70]])
    pts = xyz[nearest]
    normal = n[nearest]
    # Opposed surface normals, with cross-gap direction aligned to both normals.
    vec = pts[None] - pts[:, None]
    width = np.linalg.norm(vec, axis=-1)
    u = vec / np.maximum(width[..., None], 1e-8)
    a = np.einsum("ijk,ik->ij", u, normal)
    b = np.einsum("ijk,jk->ij", u, normal)
    valid = (
        (width > 0.003)
        & (width < 0.092)
        & (a < -0.5)
        & (b > 0.5)
        & ((normal @ normal.T) < -0.45)
    )
    cost = (
        np.linalg.norm(pts - old[0], axis=1)[:, None]
        + np.linalg.norm(pts - old[1], axis=1)[None]
        + 0.010 * (a - b)
    )
    # A thin cup wall may have poorly oriented triangle normals. Reject instead of inventing anchors.
    if not valid.any():
        raise ValueError("no opposed reachable surface patches")
    i, j = np.unravel_index(np.where(valid, cost, 1e6).argmin(), valid.shape)
    return np.stack([pts[i], pts[j]]), np.stack([normal[i], normal[j]])


def object_data(key):
    shapes = {}
    for dr in sorted((HERE / key / "objects").glob("*")):
        if not (dr / "tri.npz").exists():
            continue
        z = np.load(dr / "field.npz")
        shapes[dr.name] = (
            tensor(z["dist"].astype("f4"))[None, None],
            tensor(z["lo"]),
            tensor(z["hi"]),
            tensor(z["T"]),
        )
    return shapes


def anchors(key, fit, side, old, shapes, ev):
    n = len(old)
    targets = np.zeros((n, 5, 3))
    digit_mask = np.zeros((n, 5))
    parts = []
    w = np.zeros(n)
    obj = {}
    cloth = None
    if fit["kind"] == "cloth":
        st = Usd.Stage.Open(fit["source"])
        cloth = UsdGeom.Mesh(st.GetPrimAtPath("/root/model/triangles"))
    for e in ev:
        b, end = interval(e)
        ids = np.arange(b, end)
        span = np.arange(max(0, b - 12), min(n, end + 10))
        if not len(ids):
            continue
        digits = [0, 1]
        if cloth:
            # Material-point motion, including the surface normal of its incident triangles.
            vertex = e["vertex"]
            f = np.array(cloth.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            faces = f[np.any(f == vertex, axis=1)]
            path = []
            previous = None
            for j in span:
                v = np.asarray(cloth.GetPointsAttr().Get(int(j + 1)))
                t = v[faces]
                normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]).sum(0)
                normal /= max(np.linalg.norm(normal), 1e-8)
                if (
                    previous is None
                    and (old[j, 0] - old[j, 1]) @ normal < 0
                    or previous is not None
                    and previous @ normal < 0
                ):
                    normal = -normal
                previous = normal
                path.append(v[vertex] + np.array([[1], [-1]]) * 0.0015 * normal)
            p = np.array(path)
        else:
            name = e["object"]
            dr = HERE / key / "objects" / name
            T = shapes[name][3].cpu().numpy()
            mids = ids[len(ids) // 5 : len(ids) * 4 // 5 : 4]
            if not len(mids):
                mids = ids
            now = (old[mids] - T[mids, None, :3, 3]) @ T[mids, :3, :3]
            pads = np.median(now, axis=0)
            tri = np.load(dr / "tri.npz")["tri"]
            selected = select_surface(key, name, tri, T[0, 2, :3], pads)
            if selected is None:
                p, norm = wide_surface(tri, pads[:2])
                family = "opposed_pair"
            else:
                p, norm, digits, family = selected
            parts.append(
                {
                    "object": name,
                    "family": family,
                    "digits": digits,
                    "points_object_m": p.tolist(),
                    "begin": b,
                    "end": end,
                }
            )
            p = (
                np.einsum("pj,fij->fpi", p + 0.0007 * norm, T[span, :3, :3])
                + T[span, None, :3, 3]
            )
            mask = obj.setdefault(name, np.zeros(n, bool))
            mask[b:end] = True
        alpha = np.clip(np.minimum((span - b + 13) / 13, (end + 10 - span) / 11), 0, 1)
        alpha = alpha**2 * (3 - 2 * alpha)
        targets[np.ix_(span, digits)] = p
        digit_mask[span] = 0
        digit_mask[np.ix_(span, digits)] = 1
        w[span] = alpha
    return tensor(targets), tensor(w), obj, tensor(digit_mask), parts


def solve(h, key, iters, stride, output_root=None):
    dr = LAYOUT / key
    fit = read(dr / "fit.json")
    out = (output_root or HERE) / key
    out.mkdir(exist_ok=True)
    source = HERE / key / "worker.npz" if output_root else dr / "worker.npz"
    with np.load(source) as z:
        data = dict(z)
    local = data["local"].copy()
    n = len(local)
    shapes = object_data(key)
    # The bottle is hollow but hands must remain outside its complete envelope.
    solid_envelopes = {}
    if key.startswith("pour_redwine_") and "decanter" in shapes:
        from vessel_geometry import Exterior

        tri = np.load(HERE / key / "objects/decanter/tri.npz")["tri"]
        solid_envelopes["decanter"] = Exterior(
            tri, shapes["decanter"][3][0, 2, :3].cpu().numpy()
        )
    info = {}
    for side in "LR":
        ev = events(fit, side)
        a = ArmSkin(h, side, local, data["world_transform"], dense=True)
        grid = np.unique(
            np.r_[
                np.arange(0, n, stride),
                n - 1,
                [i for e in ev for i in interval(e) if i < n],
            ]
        ).astype(int)
        ids = torch.tensor(grid, device="cuda")
        oldpts, oldg = a.vertices(coef=a.coeff[:, :5])
        wrist = a.ids[a.js[3]]
        el = a.ids[a.js[2]]
        sh = a.ids[a.js[1]]
        goal, active, touch, digit_mask, parts = anchors(
            key, fit, side, oldpts.cpu().numpy(), shapes, ev
        )
        initial = a.params()
        q = project_params(initial[ids]).detach().clone().requires_grad_(True)
        old = oldg[ids]
        aim = old[:, wrist, :3, 3].clone()
        c, _ = table_frame(fit)
        # Lift idle path if its wrist is too low over or alongside the work surface.
        idle = 1 - active[ids]
        aim[:, 2] += idle * (c[2] + 0.115 - aim[:, 2]).clamp_min(0)
        rng = np.random.default_rng(830)
        cols = np.unique(
            np.r_[
                np.arange(5),
                rng.choice(a.count, min(350, a.count), replace=False),
                rng.choice(
                    np.arange(a.count, len(a.dom)),
                    min(120, len(a.dom) - a.count),
                    replace=False,
                ),
            ]
        )
        coef = a.coeff[:, cols].contiguous()
        dstep = tensor(np.diff(grid) / stride).clamp(min=1 / stride)
        bounds = {}
        for name, (d, lo, hi, T) in shapes.items():
            mask = np.zeros(n, bool) if name not in touch else touch[name]
            # Broad-phase includes parked-hand correction and an entire hand length.
            center = (T[ids, :3, :3] @ ((lo + hi) / 2)[:, None])[:, :, 0] + T[
                ids, :3, 3
            ]
            near = (center - aim).norm(dim=1) < (hi - lo).norm() / 2 + 0.35
            fi = torch.where(near)[0]
            if len(fi):
                bounds[name] = (
                    fi,
                    (d, lo, hi, T[ids[fi]]),
                    tensor(np.where(mask[grid], 0.0003, 0.006))[fi],
                )
        horizons = []
        for frames, degrees in [(1, 4), (15, 40)]:
            ends = np.searchsorted(grid, grid + frames)
            starts = np.flatnonzero(ends < len(grid))
            if len(starts):
                stops = ends[starts]
                limit = np.deg2rad(degrees) * (grid[stops] - grid[starts]) / frames
                horizons.append(
                    (starts, stops, tensor(2 * np.sqrt(2) * np.sin(limit / 2)))
                )
        opt = torch.optim.Adam([q], lr=0.025)
        for it in range(iters):
            if it in (int(0.67 * iters), int(0.85 * iters)):
                opt.param_groups[0]["lr"] *= 0.4
            constrained = project_params(q)
            v, g = a.vertices(ids, constrained, coef)
            d = table_distance(v, fit)
            mg = 0.006 + 0.014 * idle
            clearance = F.relu(mg[:, None] - d)
            loss = (
                clearance.amax(1).square().mean() * 110 + clearance.square().mean() * 18
            )
            for name, (fi, shape, margin) in bounds.items():
                distance = sdf(v[fi], shape)
                if name in solid_envelopes:
                    pose = shape[-1]
                    local_points = (v[fi] - pose[:, None, :3, 3]) @ pose[:, :3, :3]
                    distance = torch.minimum(
                        distance, solid_envelopes[name].distance(local_points)
                    )
                delta = F.relu(margin[:, None] - distance)
                loss += 55 * delta.amax(1).square().mean() + 6 * delta.square().mean()
            loss += (
                5
                * (g[:, wrist, :3, 3] - aim).square().sum(-1)
                * (0.75 + 0.25 * active[ids])
            ).mean()
            loss += (
                0.003
                * (
                    (g[:, wrist, :3, :3] - old[:, wrist, :3, :3]).square().sum((1, 2))
                    * (0.35 + 0.65 * active[ids])
                ).mean()
            )
            digit_error = (v[:, :5] - goal[ids]).square().sum(-1)
            mask = digit_mask[ids]
            fingertip_error = (digit_error * mask).sum(1) / mask.sum(1).clamp_min(1)
            loss += (fingertip_error * active[ids] * 110).mean()
            loss += 0.00020 * (
                (q[:, 9:] - project_params(initial[ids])[:, 9:]).square().mean()
            )
            # Encourage elbow to remain outward from the ipsilateral shoulder.
            right = tensor(fit["right"]) * a.sign
            outwards = (g[:, el, :3, 3] - g[:, sh, :3, 3]) @ right
            loss += 0.85 * F.relu(-0.025 - outwards).square().mean()
            vel = (q[1:] - q[:-1]) / dstep[:, None]
            loss += (
                0.018 * vel.square().mean()
                + 0.09 * torch.diff(vel, dim=0).square().mean()
            )
            wrist_orientation = a.rotations(constrained)[:, 3]
            for starts, stops, limit in horizons:
                chord = (
                    (wrist_orientation[stops] - wrist_orientation[starts])
                    .square()
                    .sum((1, 2))
                    .clamp_min(1e-12)
                    .sqrt()
                )
                loss += 0.45 * F.relu(chord - limit).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                q.copy_(project_params(q))
        res = q.detach().cpu().numpy()
        full = tensor(
            np.stack([np.interp(np.arange(n), grid, arr) for arr in res.T], 1)
        )
        local[:, a.js, :3, :3] = a.rotations(full).detach().cpu().numpy()
        info[side] = {
            "events": len(ev),
            "grasp_parts": parts,
            "objects_checked": list(bounds),
            "last_loss": float(loss.detach()),
        }
    data["local"] = local
    np.savez_compressed(out / "worker.npz", **data)
    write(out / "fit-quality.json", info)
    if output_root is None:
        audit(h, key, True)
    print("fit", key, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("keys", nargs="+")
    p.add_argument("--iterations", type=int, default=130)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument(
        "--output-root",
        type=Path,
        help="Fit from the latest Worker into a separate candidate directory",
    )
    args = p.parse_args()
    h = Human()
    failed = []
    for key in args.keys:
        try:
            solve(h, key, args.iterations, args.stride, args.output_root)
        except Exception:
            import traceback

            traceback.print_exc()
            failed.append(key)
    if failed:
        raise SystemExit("Failed to fit: " + ", ".join(failed))
