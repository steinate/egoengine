from baseline import freeze
from fit import *
from scipy.spatial.transform import Rotation
from scipy.ndimage import maximum_filter1d
from polish import restore


def cost_shape(verts, table, top, z, frames):
    eq = verts @ table[:, :3].T + table[:, 3]
    dist = np.minimum(eq.min(-1), top - verts[:, :, 2]).max(1)
    T = z["T_camera_cv_from_world"][frames]
    K = z["K_fx_fy_cx_cy"][frames]
    cv = verts @ T[:, :3, :3].swapaxes(1, 2) + T[:, None, :3, 3]
    xx = cv[:, :, 0] * K[:, 0, None]
    yy = cv[:, :, 1] * K[:, 1, None]
    zz = cv[:, :, 2]
    fr = np.minimum.reduce(
        (
            xx + K[:, 2, None] * zz,
            (640 - K[:, 2, None]) * zz - xx,
            yy + K[:, 3, None] * zz,
            (360 - K[:, 3, None]) * zz - yy,
            zz * 300,
        )
    )
    return np.maximum(dist, 0) * 1000, fr.max(1)


def plan(k, offset=None, directory=None):
    cfg, seed = freeze(RUN, k)
    d = dict(np.load(seed))
    h = Rig(RUN)
    l = d["local"]
    source = l.copy()
    W = d["world_transform"]
    dr = WORK / k if directory is None else directory
    dr.mkdir(exist_ok=True, parents=True)
    orig = h.fk(l, W)
    n = len(l)
    t = np.arange(n)
    model = make_model(k, d)
    L, faces, fs, fk, tab, top, z, vs, vk, *_ = model
    if offset is None:
        standing_offsets = {
            "sort_the_rubbish_1l1r": (0.0, -0.05, 0.04),
            "sort_the_rubbish_2l1r": (0.0, -0.03, 0.0),
            "sort_the_rubbish_2l2r": (0.0, -0.025, 0.045),
        }
        offset = np.array(standing_offsets.get(k, (0.0, 0.0, 0.0)))
    root = h.parents.tolist().index(-1)
    l[:, root, :3, 3] += np.linalg.solve(W[:3, :3], offset)
    g = h.fk(l, W)
    route = {}
    for si, s in enumerate("LR"):
        ids, fw = arm(h, l, g, s)
        q0 = params(h, l, ids)
        S = -1 if si == 0 else 1
        if offset.any():
            q, _ = compensate(h, l, g, s, orig, offset)
            delta = gaussian_filter1d(q - q0, 5, axis=0, mode="nearest")
            q = np.clip(q0 + delta, lo, hi)
            l[:, ids, :3, :3] = h.rest[ids, :3, :3] @ mats(q)
            restore(h, l, s, set(ids))
            post = h.fk(l, W)
            err = orig[:, ids[3], :3, 3] - post[:, ids[3], :3, 3]
            # Small residual scapular glide (in the parent frame) preserves reach at a bounded joint limit.
            l[:, ids[0], :3, 3] += (
                g[:, h.parents[ids[0]], :3, :3].swapaxes(1, 2) @ err[:, :, None]
            )[:, :, 0]
            post = h.fk(l, W)
            correction = (
                post[:, h.parents[ids[3]], :3, :3].swapaxes(1, 2)
                @ orig[:, ids[3], :3, :3]
            )
            l[:, ids[3], :3, :3] = correction
            restore(h, l, s, {ids[3]})
        else:
            err = np.zeros((n, 3))
        g = h.fk(l, W)
        w = envelope(t, cfg["interaction_windows"], k, s)
        # Only rotate an unloaded upper arm. A mostly lateral arc avoids lowering the wrist through the table.
        piv = g[:, ids[1], :3, 3]
        par = g[:, h.parents[ids[1]], :3, :3]
        G = g[:, :, :3, :].transpose(0, 1, 3, 2).reshape(n, -1, 3)
        fingeridx = np.flatnonzero((vs == si) & (vk == 0))[::7]
        armidx = np.flatnonzero((vs == si) & (vk == 1))[::12]
        sample = np.unique(
            np.r_[np.arange(0, n, 7), np.flatnonzero((w > 0) & (w < 1))[::2]]
        )
        sample0 = np.array([0])
        pc0 = L[fingeridx] @ G[0]
        mesh = np.stack([L[np.r_[fingeridx, armidx]] @ G[i] for i in sample])
        piv0 = piv[0]
        rng = np.random.default_rng(724)
        opts = np.r_[
            rng.uniform([-75, -65, -115], [90, 65, 85], (1400, 3)),
            [[0, 0, -S * 85], [20, 0, -S * 70], [0, 0, S * 90]],
        ]
        opts[:, 2] *= 1 if s == "R" else -1
        # Rank candidates at the opening with exact native pad vertices.
        offers = []
        for v in np.array_split(np.deg2rad(opts), 22):
            R = exp(v)
            pp = (pc0 - piv0) @ R.swapaxes(1, 2) + piv0
            frame = np.zeros(len(v), int)
            depth, visible = cost_shape(pp, tab, top, z, frame)
            upper = (
                h.rest[ids[1], :3, :3].T @ par[0].T @ R @ par[0] @ l[0, ids[1], :3, :3]
            )
            rv = logrot(upper)
            ang = np.linalg.norm(rv, axis=1)
            bo = h.rest[ids[2], :3, 3]
            bo = bo / np.linalg.norm(bo)
            tw = np.rad2deg(
                2
                * np.arctan2(
                    (rv @ bo) * np.sinc(ang / (2 * np.pi)) * 0.5, np.cos(ang / 2)
                )
            )
            wrist = (R @ (g[0, ids[3], :3, 3] - piv0)) + piv0
            cost = (
                70 * np.maximum(0, np.rad2deg(ang) - 151)
                + 80 * np.maximum(abs(tw) - 85, 0)
                + depth * 9
                + np.maximum(visible + 6, 0) * 3
                + np.linalg.norm(wrist - (piv0 + [S * 0.065, -0.09, -0.17]), axis=1)
                * 65
                + np.maximum(wrist[:, 1] + 0.435, 0) * 300
            )
            offers.extend(zip(cost, v))
        best = None
        # Reduce redundant candidates in the same angular neighborhood.
        directions = []
        for _, v in sorted(offers, key=lambda x: x[0]):
            if all(np.linalg.norm(v - old) > 0.17 for old in directions):
                directions.append(v)
            if len(directions) >= 100:
                break
        for v in directions:
            for lift in (
                (0, 22, 44, 68)
                if (k.endswith("1l2r") and s == "R")
                or (k.endswith("2l1r") and s == "L")
                else (0,)
            ):
                rot = exp((1 - w)[:, None] * v)
                if lift:
                    lever = (rot @ (g[:, ids[3], :3, 3] - piv)[:, :, None])[:, :, 0]
                    upward = np.cross(lever, [0.0, 0.0, 1.0])
                    upward /= np.maximum(1e-6, np.linalg.norm(upward, axis=1)[:, None])
                    rot = exp(upward * (deg(lift) * np.sin(np.pi * w))[:, None]) @ rot
                new = par.swapaxes(1, 2) @ rot @ par @ l[:, ids[1], :3, :3]
                uu = logrot(h.rest[ids[1], :3, :3].T @ new)
                ang = np.linalg.norm(uu, axis=1)
                bo = h.rest[ids[2], :3, 3]
                bo = bo / np.linalg.norm(bo)
                tw = np.rad2deg(
                    2
                    * np.arctan2(
                        (uu @ bo) * np.sinc(ang / (2 * np.pi)) * 0.5, np.cos(ang / 2)
                    )
                )
                tests = [np.max(np.rad2deg(ang)) - 154.9, np.max(abs(tw)) - 89.8]
                for lag, cap in [(1, 6), (15, 58)]:
                    tests.append(geo(new[:-lag].swapaxes(1, 2) @ new[lag:]).max() - cap)
                R = rot[sample]
                p = (mesh - piv[sample, None]) @ R.swapaxes(1, 2) + piv[sample, None]
                dep, inside = cost_shape(p[:, : len(fingeridx)], tab, top, z, sample)
                dep2, _ = cost_shape(p, tab, top, z, sample)
                idle = w[sample] == 0
                wrist = (rot @ (g[:, ids[3], :3, 3] - piv)[:, :, None])[:, :, 0] + piv
                errtable = dep2[w[sample] < 0.999].max(initial=0.0)
                znear = inside[idle].max()
                score = (
                    2000 * max(0, *tests)
                    + 80 * max(0, znear + 2)
                    + 25 * errtable
                    + 55
                    * np.linalg.norm(
                        wrist[idle.nonzero()[0][0]] - piv[0] - [S * 0.065, -0.09, -0.15]
                    )
                    + 100 * np.maximum(wrist[w == 0, 1].max() + 0.435, 0)
                )
                if best is None or score < best[0]:
                    best = (score, new, v, errtable, znear, max(tests), lift)
        score, new, v, errtable, visible, limit, lift = best
        l[:, ids[1], :3, :3] = new
        route[s] = dict(
            transition_lift_deg=lift,
            unloaded_upper_arm_world_rotvec_deg=np.rad2deg(v).tolist(),
            peak_scapular_residual_mm=float(1000 * np.linalg.norm(err, axis=1).max()),
            estimated_transition_depth_mm=float(errtable),
            idle_margin=float(-visible),
            limit=float(limit),
        )
        print(k, s, route[s], flush=True)
    d["local"] = l
    np.savez_compressed(dr / "worker.npz", **d)
    recipe = dict(stance_offset_m=offset.tolist(), sides=route)
    if k.endswith("1l1r"):
        recipe["display"] = dict(ego_mesh="both_sleeves", sleeve_start=-0.04)
    elif k.endswith("2l1r"):
        recipe["display"] = dict(ego_mesh="forearms")
    write(dr / "route.json", recipe)
    gg = h.fk(l, W)
    a = audit(model, gg)
    np.save(dr / "fit.npy", a)
    for i, s in enumerate("LR"):
        w = envelope(t, cfg["interaction_windows"], k, s)
        print(
            s,
            "idle",
            a[w == 0, i, 1:4].min(0),
            "table",
            np.round(a[:, i, 0].min() * 1000, 2),
            "table frames",
            np.where(a[:, i, 0] < 0)[0][::16],
        )
    print(
        "table/body",
        a.min(0),
        "limits",
        (measure(h, l, z["timestamp_s"])[0] - h.cap).max(),
        max(v["max_excess_deg"] for v in evaluate(h, l).values()),
        flush=True,
    )


if __name__ == "__main__":
    plan(sys.argv[1])
