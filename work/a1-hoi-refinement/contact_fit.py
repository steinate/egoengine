"""Fit oriented native distal skin patches, retain an open corridor for the rest of the hand."""

from solve_hoi import *
from validate import validate
from interaction import inspect
import sys


def fit(key, version, style="contact"):
    path = HERE / (key + "-" + version)
    out = HERE / (key + "-" + style)
    out.mkdir(exist_ok=True)
    data = dict(np.load(path / "worker.npz"))
    info = json.load(open(path / "retarget.json"))
    src, _ = inputs(key)
    parts, table, raw = geometry(key)
    grids = {}
    gs = []
    for n, (tri, m) in parts.items():
        grid, lo, hi = field(tri, HERE / key / (n + "-solid-sdf.npz"))
        grids[n] = (grid, lo, hi)
        gs.append((n, (tensor(grid)[None, None], tensor(lo), tensor(hi), tensor(m))))
    for side in ("L", "R"):
        rows = [row for row in info["contacts"] if row["side"][0].upper() == side]
        if not rows:
            continue
        h = Hand(Human(), side, data["local"], data["world_transform"], dense=True)
        full = (h.ids, h.offset, h.weights)
        orig = h.local
        T = len(orig)
        _, cross = inputs(key)
        N = len(orig)
        old = dict(np.load(SOURCE / key / "worker.npz"))
        baseline = old if len(old["local"]) == N else data
        small = Hand(h.h, side, baseline["local"], baseline["world_transform"])
        oldtips = small.vertices(small.local)[:, small.tips].cpu().numpy()
        opts = []
        selected = set(h.tips.tolist())
        rng = np.random.default_rng(22)
        selected.update(rng.choice(len(full[0]), 170, replace=False).tolist())

        def subset(idx):
            h.ids, h.offset, h.weights = [a[idx] for a in full]

        with torch.no_grad():
            for a in range(0, T, 28):
                b = min(T, a + 28)
                p = h.vertices(orig[a:b])
                dist = torch.stack(
                    [sdf(p, (s, l, u, m[a:b])) for _, (s, l, u, m) in gs]
                    + [p[:, :, 2] - table]
                ).amin(0)
                value, idx = dist.topk(8, largest=False, dim=1)
                selected.update(idx[value < 0.01].cpu().tolist())
        skin = load_skin(h.h, side, dense=True)
        dominant = skin["ids"][np.arange(len(skin["ids"])), skin["weight"].argmax(1)]
        for row in rows:
            part = row["link"]
            mode = row["mode"]
            b = row["start"]
            e = row["end_exclusive"]
            sec = part in ("food", "link1")
            c = dict(np.load(src / ("contact-second.npz" if sec else "contact.npz")))
            c.update(starts=np.array([b]), ends=np.array([e]))
            target, w, grip, rec, _ = goals(
                [(c, part, mode)], parts, oldtips, grids, table
            )
            r = rec[0]
            pads = np.array(r["points"])
            normals = np.array(r["normals"])
            if style in ("lateral", "load") and mode == "food":
                tri, m = parts[part]
                samples, tn = surface(tri, 40000)
                center = (samples.max(0) + samples.min(0)) * 0.5
                major = np.linalg.svd(samples - center, full_matrices=False)[2][0]
                up = np.array([0.0, 0.0, 1.0]) @ m[b, :3, :3]
                across = unit(np.cross(major, up))
                oldthumb = (oldtips[b, 0] - m[b, :3, 3]) @ m[b, :3, :3]
                if (oldthumb - center) @ across < 0:
                    across = -across
                for j, (sign, along) in enumerate(
                    [(1.0, 0.0), (-1.0, -0.007), (-1.0, 0.009)]
                ):
                    axis = sign * across
                    ideal = center + major * along + 0.014 * axis
                    ind = np.argmin(
                        np.linalg.norm(samples - ideal, axis=1)
                        + 0.005 * (1 - np.abs(tn @ axis))
                    )
                    pads[j] = samples[ind]
                    normals[j] = tn[ind] if tn[ind] @ axis > 0 else -tn[ind]
                if style == "load":
                    from load_grasp import choose

                    pads, normals = choose(tri, m, b, e, oldthumb)
            if style in ("feature", "effort") and mode in ("rim", "turn"):
                from load_grasp import mechanism_patches

                tri, m = parts[part]
                ref = (b + e - 1) // 2
                thumb = (oldtips[ref, 0] - m[ref, :3, 3]) @ m[ref, :3, :3]
                if style == "effort" and mode == "rim":
                    from track import loadcache

                    model = loadcache(json.load(open(src / "tracking.json"))["cache"])
                    qpos = np.load(src / "q-tracked.npy")
                    a = (c["anchor"][ref] - m[ref, :3, 3]) @ m[ref, :3, :3]
                    motion = unit(
                        np.cross(model["axis"], a - model["origin"] * model["scale"])
                    ) * np.sign(qpos[e - 1] - qpos[b])
                    thumb = a + 0.12 * motion
                pads, normals = mechanism_patches(
                    key, mode, tri, m[ref], b, e, thumb, c["anchor"][ref]
                )
            if style == "rail" and mode == "hook":
                from load_grasp import protruding_rail
                from track import loadcache

                model = loadcache(json.load(open(src / "tracking.json"))["cache"])
                tri, mat = parts[part]
                up = np.array([0.0, 0.0, 1.0]) @ mat[(b + e) // 2, :3, :3]
                pads, normals = protruding_rail(tri, unit(model["axis"]), up)
            if 0 in r["digits"]:
                # Keep the distal flesh of thumb and opposing digits on opposite sides.
                for i in range(len(normals)):
                    other = pads[1] if i == 0 else pads[0]
                    if normals[i] @ (pads[i] - other) < 0:
                        normals[i] *= -1
            m = parts[part][1]
            t = np.arange(T)
            gate = smooth((t - b + 8) / 8) * smooth((e + 6 - t) / 7)
            for i, k in enumerate(r["digits"]):
                wn = m[:, :3, :3] @ normals[i]
                goal = m[:, :3, :3] @ pads[i] + m[:, :3, 3] + 0.0005 * wn
                ids = np.flatnonzero(dominant == h.digits[3 * k + 2])
                idx = rng.choice(ids, min(len(ids), 44), replace=False)
                selected.update(idx.tolist())
                opts.append((part, k, idx, tensor(goal), tensor(wn), tensor(gate)))
        keep = list(h.tips) + sorted(selected - set(h.tips.tolist()))
        subset(keep)
        indices = {j: i for i, j in enumerate(keep)}
        with torch.no_grad():
            oldpts = h.vertices(orig)
        optrows = [
            (n, k, [indices[j] for j in ix], g, norm, wt)
            for n, k, ix, g, norm, wt in opts
        ]
        # Permit intended skin patches to touch the true surface inside the inflated grid shell.
        tol = {n: torch.zeros(T, len(keep), device="cuda") for n, _ in gs}
        for n, k, ids, _, _, wt in optrows:
            ids = [k, *ids]
            tol[n][:, ids] = torch.maximum(tol[n][:, ids], wt[:, None] * 0.004)
        joints = h.arm + h.digits
        Q = (T + 1) // 2 + 1
        v = torch.zeros(Q, 19, 3, device="cuda", requires_grad=True)
        limit = tensor(
            [
                [0.18, 0.14, 0.18],
                [0.45, 0.45, 0.45],
                [0.35, 0.025, 0.025],
                [0.48, 0.55, 0.48],
            ]
            + [[0.17, 0.08, 0.65]] * 15
        )
        opt = torch.optim.Adam([v], lr=0.022)
        if style == "wrist":
            from scipy.ndimage import gaussian_filter1d

            j = h.arm[3]
            ref = h.h.rest[j, :3, :3]
            angles = Rotation.from_matrix(ref.T @ data["local"][:, j, :3, :3]).as_euler(
                "YXZ"
            )
            bounds = np.deg2rad([95.0, 45.0, 45.0])
            angles = gaussian_filter1d(
                np.clip(angles, -bounds * 0.95, bounds * 0.95),
                5,
                axis=0,
                mode="nearest",
            )
            init = np.arctanh(angles / bounds)
            wi = torch.nn.Parameter(tensor(init[np.linspace(0, T - 1, Q, dtype=int)]))
            limit_w = tensor(bounds)
            opt = torch.optim.Adam([v, wi], lr=0.018)

        steps = (
            320
            if style in ("lateral", "load", "feature", "wrist", "effort", "rail")
            else 185
        )
        for it in range(steps):
            q = F.interpolate(
                v.flatten(1).T[None], size=T, mode="linear", align_corners=True
            )[0].T.reshape(T, 19, 3)
            loc = orig.clone()
            loc[:, joints, :3, :3] = orig[:, joints, :3, :3] @ rotation(
                q.tanh() * limit
            )
            if style == "wrist":
                wa = (
                    F.interpolate(
                        wi.T[None], size=T, mode="linear", align_corners=True
                    )[0].T.tanh()
                    * limit_w
                )
                eye = torch.eye(3, device="cuda")
                wr = (
                    rotation(wa[:, 0, None] * eye[1])
                    @ rotation(wa[:, 1, None] * eye[0])
                    @ rotation(wa[:, 2, None] * eye[2])
                )
                loc[:, h.arm[3], :3, :3] = h.rest[h.arm[3], :3, :3] @ wr
            p = h.vertices(loc)
            ds = torch.stack(
                [sdf(p, g) + tol[n] for n, g in gs] + [p[:, :, 2] - table]
            ).amin(0)
            pen = (F.relu(0.002 - ds) * 100).square().amax(1)
            loss = (
                5.5 * (pen.mean() + pen.topk(max(1, T // 20)).values.mean())
                + 0.028 * ((p - oldpts) * 100).square().mean()
                + 0.75 * q.square().mean()
                + 4 * (q[1:] - q[:-1]).square().mean()
            )
            for n, k, ids, g, norm, wt in optrows:
                delta = p[:, k] - g
                side = ((p[:, ids] - g[:, None]) * norm[:, None]).sum(-1)
                tip = ((delta * 100).square().sum(-1) * wt).sum() / wt.sum()
                plane = (
                    (F.relu(-0.001 - side) * 100).square().topk(5, dim=1).values.mean(1)
                    * wt
                ).sum() / wt.sum()
                loss += 2.5 * tip + 4 * plane
                if style in ("effort", "rail"):
                    center = side.mean(1)
                    effort = (F.relu(0.006 - center) * 100).square()
                    loss += 9 * (wt * effort).sum() / wt.sum()
                    loss += (
                        2
                        * (wt * (delta * 100).square().sum(-1))
                        .topk(max(1, T // 10))
                        .values.mean()
                    )
                if style in ("lateral", "load") and n == "food":
                    palm = [i for i, j in enumerate(keep) if dominant[j] == h.arm[3]]
                    if palm:
                        above = F.relu(g[:, 2] + 0.04 - p[:, palm, 2].mean(1))
                        loss += (wt * (above * 100).square()).sum() / wt.sum()
                    hard = F.relu(table + 0.001 - p[:, :, 2].amin(1)) * 100
                    loss += 3 * (hard.square() * wt).sum() / wt.sum()
                    if style == "load":
                        physical = torch.stack(
                            [sdf(p, g) for _, g in gs] + [p[:, :, 2] - table]
                        ).amin(0)
                        excess = F.relu(-0.003 - physical) * 100
                        loss += (
                            14
                            * excess.square()
                            .amax(1)
                            .topk(max(1, T // 16))
                            .values.mean()
                        )
            if style == "wrist":
                vel = (wa[1:] - wa[:-1]).norm(dim=1)
                loss += (
                    0.15 * wa.square().mean()
                    + 100
                    * F.relu(vel - 0.09).square().topk(max(1, T // 10)).values.mean()
                    + 3 * (wi[1:] - wi[:-1]).square().mean()
                )
            if it < steps - 1:
                opt.zero_grad()
                loss.backward()
                opt.step()
            if it == int(0.72 * steps):
                opt.param_groups[0]["lr"] = 0.008
        data["local"] = loc.detach().cpu().numpy()
    np.savez_compressed(out / "worker.npz", **data)
    (out / "retarget.json").write_text(json.dumps(info, indent=2))
    validate(key, out.name)
    inspect(key, out.name)


if __name__ == "__main__":
    fit(*sys.argv[1:])
