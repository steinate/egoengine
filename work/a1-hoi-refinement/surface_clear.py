"""Re-fit using the skin and cuff vertices that actually violated clearance over the clip."""

from surface_fit import *
from surface_audit import evaluate


def hook_targets(tar, norm, door, triangles):
    basis, front, lo, hi = door
    bar = triangles[(triangles @ basis[0]).min(1) > front + 0.004]
    local = tar @ basis.T
    # Put the thumb on the front face. Approach the back face with the other
    # fingertips by curling around the free side of the handle.
    for j in range(3):
        left, right = sorted([local[0, 1], local[j or 1, 1]])
        xy = left + (right - left) * (0.38 if j == 0 else 0.83)
        n = basis[0] * (1 if j == 0 else -1)
        start = np.array([front, xy, local[j, 2]]) @ basis + n * 0.1
        tar[j] = raycast(bar, start[None], -n[None])[0]
        norm[j] = n
    return tar, norm


def fit(key, balanced=False, hook=False):
    src = HERE / (key + "-surface-fit")
    out = HERE / (
        key
        + (
            "-surface-hook"
            if hook
            else "-surface-grip" if balanced else "-surface-clear"
        )
    )
    out.mkdir(exist_ok=True)
    w = dict(
        np.load(
            (
                HERE / (key + ("-surface-grip" if hook else "-surface-clear"))
                if balanced
                else src
            )
            / "worker.npz"
        )
    )
    info = json.load(open(src / "retarget.json"))
    parts, table, _ = geometry(key)
    result = {}
    T = len(w["time"])
    t = np.arange(T)
    for side in sorted({r["side"][0].upper() for r in info["contacts"]}):
        rows = [r for r in info["contacts"] if r["side"][0].upper() == side]
        human = Human()
        full, dom, nskin = surface_skin(human, side, True)
        h = Hand(human, side, w["local"], w["world_transform"], skin=full)
        r = rows[0]
        tri, M = parts[r["link"]]
        tar, norm, door = target(key, r["link"], tri)
        if hook:
            tar, norm = hook_targets(tar, norm, door, tri)
        m = tensor(M)
        grids = []
        for name, (tt, mm) in parts.items():
            grid, lo, hi = field(tt, HERE / key / (name + "-solid-sdf.npz"))
            grids.append((tensor(grid)[None, None], tensor(lo), tensor(hi), tensor(mm)))

        def dist(p, at):
            scene = torch.stack(
                [sdf(p, (g, l, u, m[at])) for g, l, u, m in grids]
                + [p[:, :, 2] - table]
            ).amin(0)
            if door:
                local = (p - m[at, None, :3, 3]) @ m[at, :3, :3]
                scene = torch.minimum(scene, door_clearance(local, door))
            return scene

        for cycle in range(2):
            top = set(range(5))
            patches = []
            digits = [0, 1, 2] if door else [1, 2, 3]
            for j in digits:
                ids = np.flatnonzero(dom == h.digits[j * 3 + 2])
                top.update(ids.tolist())
                patches.append(ids)
            for a in range(0, T, 10):
                at = t[a : a + 10]
                pp = h.vertices(h.local[at])
                ds = dist(pp, at)
                for sl, offset in [(ds[:, :nskin], 0), (ds[:, nskin:], nskin)]:
                    ix = sl.topk(6, dim=1, largest=False)
                    top.update((offset + ix.indices[ix.values < 0.007]).cpu().tolist())
            ids = np.array(sorted(top))
            subset = {
                k: (v[ids] if k != "tips" else np.arange(5)) for k, v in full.items()
            }
            hand = Hand(
                human, side, h.local.cpu().numpy(), w["world_transform"], skin=subset
            )
            js = h.arm + h.digits
            P = np.concatenate(
                [
                    hand.vertices(hand.local[a : a + 15]).cpu().numpy()
                    for a in range(0, T, 15)
                ]
            )
            knots = np.unique(np.r_[np.arange(0, T, 4), T - 1])
            B = tensor(make_interp_spline(knots, np.eye(len(knots)), k=3)(t))
            v = torch.zeros((len(knots), len(js), 3), device="cuda", requires_grad=True)
            opt = torch.optim.Adam([v], lr=0.017)
            lim = tensor(
                [
                    [0.19, 0.19, 0.19],
                    [0.49, 0.49, 0.49],
                    [0.42, 0.06, 0.06],
                    [0.65, 0.65, 0.65],
                ]
                + [[0.24, 0.14, 0.5]] * 15
            )
            base = tensor(P)
            anchor = tensor(tar @ M[:, :3, :3].transpose(0, 2, 1) + M[:, None, :3, 3])
            ng = tensor(norm @ M[:, :3, :3].transpose(0, 2, 1))
            gate = tensor(
                np.maximum.reduce(
                    [
                        ease(
                            np.minimum(
                                (t - (r["start"] - 8)) / 8,
                                (r["end_exclusive"] + 8 - t) / 8,
                            )
                        )
                        for r in rows
                    ]
                )
            )
            patchids = [np.searchsorted(ids, j) for j in patches]
            margin = tensor(np.where(ids < nskin, -0.0004, 0.003))
            if balanced:
                distal = np.isin(dom[ids], [h.digits[3 * j + 2] for j in digits])
                margin = tensor(
                    np.where(distal, -0.003, np.where(ids < nskin, -0.0008, 0.0025))
                )
            for it in range(180):
                at = t[it % 2 :: 2]
                corr = (B[at] @ v.flatten(1)).reshape(len(at), -1, 3).tanh() * lim
                loc = hand.local[at].clone()
                loc[:, js, :3, :3] = loc[:, js, :3, :3] @ rotation(corr)
                p = hand.vertices(loc)
                ds = dist(p, at)
                pen = (torch.relu(margin - ds) * 100).square().amax(1)
                e = (p - base[at]) * 100
                acc = (p[2:, :5] - 2 * p[1:-1, :5] + p[:-2, :5]) * 30
                loss = (
                    48 * (pen.mean() + pen.topk(max(3, len(at) // 16)).values.mean())
                    + 0.18 * e.square().mean()
                    + 0.25 * corr.square().mean()
                    + 1.1 * (v[1:] - v[:-1]).square().mean()
                    + 4 * acc.square().mean()
                )
                for j, ix in zip(digits, patchids):
                    dx = (p[:, ix] - anchor[at, None, j]) * 100
                    normal = (dx * ng[at, None, j]).sum(-1)
                    score = dx.square().sum(-1) * 0.32 + 4 * (normal - 0.10).square()
                    if balanced:
                        near = (p[:, ix] - p[:, None, j]).norm(dim=-1)
                        score = score + torch.relu(near - 0.014).square() * 1e6
                        signed = (dx * ng[at, None, j]).sum(-1)
                        within = dx.square().sum(-1) - signed.square() < 2.2**2
                        wall = torch.relu(-signed - 0.02).square() * within
                        loss += 10 * (wall.amax(1) * gate[at]).mean()
                    loss += (19 if balanced else 2.4) * (
                        gate[at] * score.topk(5, largest=False).values.mean(1)
                    ).mean()
                if balanced and door:
                    plane = door_clearance(
                        (p - m[at, None, :3, 3]) @ m[at, :3, :3], door
                    )
                    err = torch.relu(0.001 - plane).square().amax(1) * 1e4
                    loss += 90 * (
                        err.mean() + err.topk(max(2, len(at) // 20)).values.mean()
                    )
                opt.zero_grad()
                loss.backward()
                opt.step()
                if it == 115:
                    opt.param_groups[0]["lr"] = 0.006
            with torch.no_grad():
                corr = (B @ v.flatten(1)).reshape(T, -1, 3).tanh() * lim
                new = hand.local.clone()
                new[:, js, :3, :3] = new[:, js, :3, :3] @ rotation(corr)
                h.local = new
        w["local"] = h.local.cpu().numpy()
        result[side] = dict(after=metrics(hand, new, rows))
    np.savez_compressed(out / "worker.npz", **w)
    (out / "retarget.json").write_text(json.dumps(info))
    (out / "fit.json").write_text(json.dumps(result))
    report = {
        "before": json.load(open(src / "surface-audit.json"))["before"],
        "after": evaluate(key, out, parts, table),
    }
    (out / "surface-audit.json").write_text(json.dumps(report, indent=2))
    print(key, report, flush=True)


if __name__ == "__main__":
    for key in [a for a in sys.argv[1:] if not a.startswith("--")]:
        fit(key, "--balanced" in sys.argv or "--hook" in sys.argv, "--hook" in sys.argv)
