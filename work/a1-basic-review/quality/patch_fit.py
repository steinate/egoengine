"""Refit persistent opposing skin patches and penalize surrounding collisions over the complete motion."""

from stabilize import *
from contacts import verify
from scipy.spatial import cKDTree
from scene_contacts import surface


def fit_side(h, key, side, src, fit, shapes):
    l = src["local"]
    n = len(l)
    a = ArmSkin(h, side, l, src["world_transform"], True)
    ev = events(fit, side)
    if not ev:
        return l[:, a.js, :3, :3]
    qref = project_params(a.params())
    fs = np.unique(
        np.r_[np.arange(0, n, 3), n - 1, [v for x in ev for v in interval(x) if v < n]]
    )
    ix = torch.tensor(fs, device="cuda")
    rng = np.random.default_rng(922)
    contacts = []
    masks = {}
    subset = set(range(5))
    for x in ev:
        k = x["object"]
        T = shapes[k][3]
        b, e = interval(x)
        mask = masks.setdefault(k, np.zeros(len(ix), bool))
        mask |= (fs >= b) & (fs < e)
        sample = np.unique(np.linspace(b, e - 1, min(24, e - b)).astype(int))
        with torch.no_grad():
            p, _ = a.vertices(sample)
        metric = (
            ((p - T[sample, None, :3, 3]) @ T[sample, :3, :3])
            .median(0)
            .values.cpu()
            .numpy()
        )
        tri = np.load(HERE / key / "objects" / k / "tri.npz")["tri"]
        dst, norm = wide_surface(tri, metric[:2])
        surf, sn = surface(tri, 70000)
        tree = cKDTree(surf)
        weight = np.clip(np.minimum((fs - b + 12) / 12, (e + 10 - fs) / 10), 0, 1)
        weight = weight**2 * (3 - 2 * weight)
        ids = np.where(weight > 0)[0]
        global_frames = fs[ids]
        for group in range(2):
            allowed = [
                h.idx(side + "_" + finger + str(j))
                for finger in (["Thumb"] if group == 0 else ["Index", "Mid", "Ring"])
                for j in (2, 3)
            ]
            eligible = np.flatnonzero(np.isin(a.dom, allowed))
            eligible = eligible[eligible >= 5]
            rank = np.argsort(np.linalg.norm(metric[eligible] - dst[group], axis=1))
            # Choose an adjacent patch of skin on a single distal segment.
            nearest = eligible[rank[0]]
            same = eligible[a.dom[eligible] == a.dom[nearest]]
            selected = same[
                np.argsort(np.linalg.norm(metric[same] - metric[nearest], axis=1))[:7]
            ]
            local = metric[selected] - metric[selected].mean(0)
            local -= np.outer(local @ norm[group], norm[group])
            desired = dst[group] + local
            nn = tree.query(desired, k=90)[1]
            pick = np.argmin(
                np.linalg.norm(surf[nn] - desired[:, None], axis=2)
                + 0.01 * (1 - (sn[nn] * norm[group]).sum(2)),
                axis=1,
            )
            pick = nn[np.arange(len(selected)), pick]
            target = (
                tensor(surf[pick] - 0.0002 * sn[pick])[None]
                @ T[global_frames, :3, :3].transpose(1, 2)
                + T[global_frames, None, :3, 3]
            )
            contacts.append((ids, selected, target, tensor(weight[ids])))
            subset.update(selected.tolist())
    # Keep collision witnesses from the incoming pose for all targets and fixtures.
    for i in range(0, len(ix), 15):
        frames = ix[i : i + 15]
        v, _ = a.vertices(frames)
        subset.update(
            table_distance(v, fit).topk(2, largest=False).indices.reshape(-1).tolist()
        )
        for d, lo, hi, T in shapes.values():
            dist = sdf(v, (d, lo, hi, T[frames]))
            vals, j = dist.topk(4, largest=False)
            subset.update(j[vals < 0.009].reshape(-1).tolist())
    subset.update(rng.choice(a.count, min(240, a.count), replace=False))
    cols = np.array(sorted(subset))
    index = {v: i for i, v in enumerate(cols)}
    cf = a.coeff[:, cols].contiguous()
    q = qref[ix].clone().requires_grad_(True)
    gref = a.vertices(ix, coef=a.coeff[:, :1])[1]
    opt = torch.optim.Adam([q], lr=0.014)
    wrist = a.ids[a.js[3]]
    for it in range(155):
        if it in (92, 130):
            opt.param_groups[0]["lr"] *= 0.4
        pred = project_params(q)
        v, g = a.vertices(ix, pred, cf)
        clear = F.relu(0.005 - table_distance(v, fit))
        loss = (
            250 * clear.amax(1).square().mean()
            + 0.008 * (pred[:, :9] - qref[ix, :9]).square().mean()
        )
        loss += 1.0 * (g[:, wrist, :3, 3] - gref[:, wrist, :3, 3]).square().mean()
        for k, (d, lo, hi, T) in shapes.items():
            s = sdf(v, (d, lo, hi, T[ix]))
            margin = tensor(
                np.where(masks.get(k, np.zeros(len(ix), bool)), -0.0006, 0.003)
            )
            err = F.relu(margin[:, None] - s)
            loss += 160 * err.amax(1).square().mean() + 5 * err.square().mean()
        for ids, selected, target, w in contacts:
            vv = v[ids][:, [index[i] for i in selected]]
            loss += (
                65 * ((vv - target).square().sum(-1).mean(1) * w).mean() / len(contacts)
            )
        dt = tensor(np.diff(fs) / 3).clamp(min=1 / 3)
        vel = torch.diff(pred, dim=0) / dt[:, None]
        loss += (
            0.035 * vel.square().mean() + 0.23 * torch.diff(vel, dim=0).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            q.copy_(project_params(q))
    fitq = q.detach().cpu().numpy()
    full = np.stack([np.interp(np.arange(n), fs, y) for y in fitq.T], 1)
    return a.rotations(tensor(smoothed(h, a, full))).cpu().numpy()


def score(report, table):
    return (
        sum(s["table_fail_frames"] for s in table.values()),
        sum(
            max(0, -v["min_mm"] - 2)
            for s in "LR"
            for v in report[s]["objects"].values()
        ),
        sum(
            1 - min(1, r["bilateral_patch_fraction"] / 0.95)
            for s in "LR"
            for r in report[s]["holds"]
        ),
    )


def refine(h, key):
    dr = HERE / key
    fit = read(LAYOUT / key / "fit.json")
    if fit["kind"] == "cloth":
        return
    before = read(dr / "contacts.json")
    bt = read(dr / "candidate-audit.json")
    backup = dr / "pre-patch.npz"
    src = dr / "worker.npz"
    if not backup.exists():
        os.link(src, backup)
    data = dict(np.load(backup))
    shapes = object_data(key)
    for side in "LR":
        a = [
            h.idx(side + "_" + s)
            for s in ["Clavicle", "Upperarm", "Forearm", "Hand"]
            + [f + str(j) for f in h.fingers for j in (1, 2, 3)]
        ]
        data["local"][:, a, :3, :3] = fit_side(h, key, side, data, fit, shapes)
    p = dr / "patch.npz"
    np.savez_compressed(p, **data)
    tmp = dr / "worker-trial.npz"
    os.link(p, tmp)
    tmp.replace(src)
    accepted = False
    try:
        after = verify(h, key)
        at = audit(h, key, True)
        old = score(before, bt)
        new = score(after, at)
        # Reject worsening penetration or loss of established supported holds.
        accepted = (
            new[0] <= old[0]
            and new[1] <= old[1] + 0.1
            and new[2] <= old[2]
            and (new[2] < old[2] - 0.02 or new[1] < old[1] - 1.0)
        )
        write(
            dr / "patch-comparison.json",
            dict(old=old, new=new, accepted=bool(accepted)),
        )
        print(key, old, new, accepted, flush=True)
    finally:
        if not accepted:
            os.link(backup, tmp)
            tmp.replace(src)
            write(dr / "contacts.json", before)
            write(dr / "candidate-audit.json", bt)


if __name__ == "__main__":
    h = Human()
    for k in sys.argv[1:] or [r["key"] for r in read(LAYOUT / "tasks.json")]:
        try:
            refine(h, k)
        except Exception:
            import traceback

            traceback.print_exc()
