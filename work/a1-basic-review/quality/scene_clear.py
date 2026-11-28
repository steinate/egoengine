"""Clear actual rigid props and fixtures using dense skin collision witnesses throughout the clip."""

from patch_fit import *
from quality import tensor


def clear_side(h, key, side, l, w, fit, shapes, current):
    a = ArmSkin(h, side, l, w, True)
    n = len(l)
    q0 = project_params(a.params())
    q = q0.clone()
    bad = [k for k, v in current["objects"].items() if v["min_mm"] < -2]
    if not bad:
        return l[:, a.js, :3, :3]
    active = {k: np.zeros(n, bool) for k in shapes}
    for x in events(fit, side):
        b, e = interval(x)
        active[x["object"]][b:e] = True
    for cycle in range(3):
        scored = np.ones(n)
        witness = set(range(5))
        with torch.no_grad():
            for i in range(0, n, 30):
                sl = slice(i, i + 30)
                v, _ = a.vertices(sl, q[sl])
                vals, ids = table_distance(v, fit).topk(3, largest=False)
                witness.update(ids[vals < 0.007].tolist())
                for k, (D, lo, hi, T) in shapes.items():
                    sd = sdf(v, (D, lo, hi, T[sl]))
                    vals, ids = sd.topk(4, largest=False)
                    witness.update(ids[vals < 0.006].tolist())
                    scored[sl] = np.minimum(scored[sl], vals[:, 0].cpu().numpy())
        if scored.min() > -0.0018:
            break
        from scipy.ndimage import maximum_filter1d

        fullix = np.where(maximum_filter1d((scored < -0.0012).astype(int), 31) > 0)[0]
        grid = fullix[::2]
        if len(grid) < 2:
            break
        ii = torch.tensor(grid, device="cuda")
        coeff = a.coeff[:, sorted(witness)].contiguous()
        before, _ = a.vertices(ii, q0[ii], coeff)
        params = q[ii].clone().requires_grad_(True)
        opt = torch.optim.Adam([params], lr=0.01)
        ranges = {}
        for k, (D, lo, hi, T) in shapes.items():
            with torch.no_grad():
                d = sdf(before, (D, lo, hi, T[ii])).min(1).values
            frames = torch.where(d < 0.13)[0]
            if len(frames):
                ranges[k] = (
                    frames,
                    (D, lo, hi, T[ii[frames]]),
                    tensor(
                        np.where(active[k][grid[frames.cpu().numpy()]], -0.0004, 0.003)
                    ),
                )
        time = tensor(np.diff(grid)).clamp(min=1)
        dt = time[:, None]
        intent = tensor(np.array(list(active.values())).any(0)[grid])
        for it in range(72):
            if it == 47:
                opt.param_groups[0]["lr"] *= 0.4
            pp = project_params(params)
            v, g = a.vertices(ii, pp, coeff)
            loss = 500 * F.relu(0.005 - table_distance(v, fit)).amax(1).square().mean()
            for ind, part, margin in ranges.values():
                dist = sdf(v[ind], part)
                loss += 1100 * F.relu(margin[:, None] - dist).amax(1).square().mean()
            loss += (
                5 * (v[:, :5] - before[:, :5]).square().sum(2).mean(1) * (0.2 + intent)
            ).mean()
            delta = pp - q0[ii]
            loss += (
                0.006 * delta.square().mean()
                + 0.18 * (torch.diff(delta, dim=0) / dt).square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                params.copy_(project_params(params))
        base = q.cpu().numpy()
        value = params.detach().cpu().numpy()
        # Only interpolate inside one connected correction window.
        new = base.copy()
        for segment in np.split(fullix, np.where(np.diff(fullix) > 1)[0] + 1):
            keep = (grid >= segment[0]) & (grid <= segment[-1])
            if not keep.any():
                continue
            offs = np.stack(
                [
                    np.interp(segment, grid[keep], y)
                    for y in (value[keep] - base[grid[keep]]).T
                ],
                1,
            )
            fade = np.minimum(
                (
                    np.clip((segment - segment[0]) / 6, 0, 1)
                    if segment[0] > 0
                    else np.ones(len(segment))
                ),
                (
                    np.clip((segment[-1] - segment) / 6, 0, 1)
                    if segment[-1] < n - 1
                    else np.ones(len(segment))
                ),
            )
            new[segment] += offs * fade[:, None]
        q = tensor(smoothed(h, a, new))
    return a.rotations(q).cpu().numpy()


def run_clear(h, k):
    dr = HERE / k
    src = dr / "worker.npz"
    bt = read(dr / "candidate-audit.json")
    before = read(dr / "contacts.json")
    fit = read(LAYOUT / k / "fit.json")
    if (
        fit["kind"] == "cloth"
        or min(v["min_mm"] for s in "LR" for v in before[s]["objects"].values()) >= -2
    ):
        return
    oldverdict = dr / "passive_dynamics-verdict.json"
    backup = dr / "pre-clear.npz"
    if not backup.exists():
        os.link(src, backup)
    data = dict(np.load(src))
    shapes = object_data(k)
    for s in "LR":
        a = ArmSkin(h, s, data["local"], data["world_transform"], False)
        data["local"][:, a.js, :3, :3] = clear_side(
            h, k, s, data["local"], data["world_transform"], fit, shapes, before[s]
        )
    trial = dr / "clear.npz"
    np.savez_compressed(trial, **data)
    tmp = dr / "clear-new.npz"
    os.link(trial, tmp)
    tmp.replace(src)
    ok = False
    try:
        after = verify(h, k)
        at = audit(h, k, True)
        old = score(before, bt)
        new = score(after, at)
        # Preserve established contacts and clean opening across all props.
        firstok = all(
            o["opening_mm"]
            >= (
                -2
                if any(
                    x["object"] == name and interval(x)[0] == 0 for x in events(fit, s)
                )
                else 8
            )
            for s in "LR"
            for name, o in after[s]["objects"].items()
        )
        holds = all(
            vv["bilateral_patch_fraction"] >= v["bilateral_patch_fraction"] - 0.01
            for s in "LR"
            for v, vv in zip(before[s]["holds"], after[s]["holds"])
        )
        ok = bool(
            new[0] == 0
            and new[1] < old[1] - 0.25
            and holds
            and firstok
            and all(
                after[s]["max_joint_step_deg"] <= 12
                and after[s]["max_joint_step_change_deg"] <= 4
                for s in "LR"
            )
        )
        write(dr / "scene-clear.json", dict(old=old, new=new, accepted=ok))
        print(k, old, new, ok, flush=True)
    finally:
        if not ok:
            os.link(backup, tmp)
            tmp.replace(src)
            write(dr / "contacts.json", before)
            write(dr / "candidate-audit.json", bt)


if __name__ == "__main__":
    h = Human()
    for k in sys.argv[1:] or [r["key"] for r in read(LAYOUT / "tasks.json")]:
        try:
            run_clear(h, k)
        except Exception:
            import traceback

            traceback.print_exc()
