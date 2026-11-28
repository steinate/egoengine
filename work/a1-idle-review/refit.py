"""Route unloaded hands around the near table edge using native skinned vertices as constraints."""

from inspect_pose import *
from joints import exp, logrot
from scipy.ndimage import gaussian_filter1d
from fit import lo, hi
import argparse
from scipy.optimize import least_squares
from replan import FINGERS


def plane_cloud(model, tablegeo, G):
    cloud = model @ G[:, :3, :].transpose(0, 2, 1).reshape(-1, 3)
    eq, top = tablegeo
    return np.c_[cloud[:, :2] @ eq[:, :2].T + eq[:, 2], cloud[:, 2] - top].max(1).min()


def optimize(k):
    dr = root / "final" / k
    dest = root / "trial" / k
    dest.mkdir(exist_ok=True, parents=True)
    prior = read(dr / "idle.json")
    cfg = read(reg / k / "config.json")
    m = cfg["views"][cfg["default_view"]]["input"]
    d = dict(np.load(reg / k / "worker.npz"))
    h = Rig(run)
    orig = d["local"].copy()
    loc = d["local"]
    g = h.fk(orig, d["world_transform"])
    n = len(loc)
    t = np.arange(n) / 30
    surface = table(m)
    cams = {
        v: dict(np.load(reg / k / "views" / v / "extrinsics.npz"))
        for v, r in cfg["views"].items()
        if v == "eyes" or (v == "tasks" and not r["input"].get("full_body"))
    }
    a = g[0, h.idx("R_Upperarm"), :3, 3] - g[0, h.idx("L_Upperarm"), :3, 3]
    a[2] = 0
    a /= np.linalg.norm(a)
    forward = np.cross([0, 0, 1.0], a)
    previous = dict(np.load(dr / "worker.npz")) if (dr / "worker.npz").exists() else None
    checks = read(dr / "physical.json") if (dr / "physical.json").exists() else None
    rep = {}
    ok = True
    for s in "LR":
        pre = prior["sides"][s]
        windows = pre["contacts"]
        ix, fw = arm(h, orig, g, s)
        q0 = params(h, orig, ix)
        fingers = [h.idx(s + "_" + finger + str(i)) for finger in FINGERS for i in (1, 2, 3)]
        allj = ix + fingers
        if previous is not None:
            loc[:, allj] = previous["local"][:, allj]
        if (
            not pre["transition"]
            and not pre["parked"]
            or (
                checks
                and all(
                    v.get("new_intrusion_frames", 0) == 0
                    for v in checks["sides"][s].values()
                    if isinstance(v, dict)
                )
                and max(
                    checks["wrist"][s]["world_step_deg"] / 7,
                    checks["wrist"][s]["world_half_second_deg"] / 72,
                )
                <= 1
            )
        ):
            rep[s] = pre
            continue
        L = sparse.load_npz(root / (s + ".npz"))
        si = 1 if s == "R" else -1
        sign = 1 if s == "R" else -1
        ftarget = {}
        for j in fingers:
            seq = "XYZ" if h.names[j][-1] == "1" else "ZYX"
            old = euler(h.rest[j, :3, :3].T @ orig[:, j, :3, :3], seq)
            target = np.zeros(3)
            target[2 if seq == "XYZ" else 0] = sign * np.deg2rad(
                12 if "Thumb" in h.names[j] else 18
            )
            ftarget[j] = (seq, old, target)
        qbest = None
        baseback = 0.0

        def evaluate_static(b):
            rest = park(h, orig, g, s, a, forward, b)
            local = orig[[0]].copy()
            local[:, ix, :3, :3] = h.rest[ix, :3, :3] @ mats(rest[None])
            for j, (seq, old, target) in ftarget.items():
                local[:, j, :3, :3] = (
                    h.rest[j, :3, :3] @ Rotation.from_euler(seq, target).as_matrix()
                )
            gg = h.fk(local, d["world_transform"])[0]
            return rest, plane_cloud(L, surface, gg) if surface else 1.0

        for b in np.arange(0, 2.81, 0.10):
            rest, clear = evaluate_static(b)
            qbest = rest
            baseback = b
            if clear > 0.018:
                break
        # Dense frames in the original held interval remain bit-identical. Unloaded transitions
        # pass via a flexed elbow beside the ribcage before reaching over the top.
        opts = []
        from scipy.spatial.transform import Rotation as R

        def mk(width, via_frac, elbow, backangle):
            w = weights(n, windows, bool(windows), width)
            qs = q0.copy()
            for b, z in spans(w < 1):
                ff = np.arange(b, z)
                ww = w[ff]
                if b > 0 and z < n and len(ff) > width * 2:
                    mid = ff[np.argmin(ww)]
                    groups = [ff[ff <= mid], ff[ff > mid]]
                else:
                    groups = [ff]
                for f in groups:
                    if not len(f):
                        continue
                    # Choose the nearest boundary pose of this same interaction.
                    ii = int(f[np.argmax(w[f])])
                    anchor = q0[ii].copy()
                    if ii + 1 < n and w[ii + 1] == 1:
                        anchor = q0[ii + 1].copy()
                    elif ii and w[ii - 1] == 1:
                        anchor = q0[ii - 1].copy()
                    via = qbest.copy()
                    via[5] = np.deg2rad(elbow)
                    # Rotate the raised arm in the vertical/sagittal plane while lifting the elbow.
                    parent = g[0, h.parents[ix[1]], :3, :3] @ h.rest[ix[1], :3, :3]
                    via[2:5] = R.from_matrix(
                        parent.T
                        @ R.from_rotvec(a * np.deg2rad(backangle)).as_matrix()
                        @ parent
                        @ R.from_rotvec(qbest[2:5]).as_matrix()
                    ).as_rotvec()
                    u = w[f]
                    v = (1 - u)[:, None]
                    # Quadratic Bezier with original motions at the active end. Width controls smooth handoff.
                    qs[f] = v * v * qbest + 2 * v * u[:, None] * via + u[:, None] ** 2 * anchor
                    endmix = smooth((u - 0.74) / 0.26)
                    qs[f] += (q0[f] - anchor) * endmix[:, None]
            qs = np.clip(qs, lo, hi)
            return w, qs

        # Rank on wrist-relative native surface probes in the modified frames.
        sample = np.unique(np.r_[np.arange(0, n, 6), n - 1])
        LL = L[::20]
        limit = {}
        oldgap = np.zeros(n)
        if surface:
            for i in range(n):
                oldgap[i] = min(0, plane_cloud(LL, surface, g[i]))
        for width in (65, 90, 115, 145, 185):
            if not windows and opts:
                break
            for elbow in (18,) if not windows else (65, 100, 135, 142):
                for ba in (0,) if not windows else (-45, 0, 35, 70, 100):
                    w, qs = mk(width, 0.5, elbow, ba)
                    local = orig[sample].copy()
                    local[:, ix, :3, :3] = h.rest[ix, :3, :3] @ mats(qs[sample])
                    for j, (seq, old, targ) in ftarget.items():
                        av = targ + (old[sample] - targ) * w[sample, None]
                        local[:, j, :3, :3] = h.rest[j, :3, :3] @ R.from_euler(seq, av).as_matrix()
                    gg = h.fk(local, d["world_transform"])
                    changed = w[sample] < 1
                    obstacle = (
                        max(
                            [
                                max(0, 0.003 + oldgap[i] - plane_cloud(LL, surface, G))
                                for i, G in zip(sample[changed], gg[changed])
                            ]
                            or [0]
                        )
                        if surface
                        else 0
                    )
                    twist = max(abs(humeral(h, local, s)))
                    wr = gg[:, ix[-1], :3, :3]
                    rate = geo(wr[1:] @ wr[:-1].swapaxes(1, 2)) / np.diff(sample)
                    score = (
                        obstacle * 250
                        + max(0, twist - 89.7) * 0.6
                        + max(0, rate.max() - 5) * 2
                        + width * 0.0004
                    )
                    opts.append((score, width, elbow, ba))
        for score, width, elbow, ba in sorted(opts)[:25]:
            w, qs = mk(width, 0.5, elbow, ba)
            ff = np.flatnonzero(w < 1)
            loc[:, allj] = orig[:, allj]
            loc[ff[:, None], ix, :3, :3] = h.rest[ix, :3, :3] @ mats(qs[ff])
            for j, (seq, old, targ) in ftarget.items():
                angle = targ + (old[ff] - targ) * w[ff, None]
                loc[ff, j, :3, :3] = h.rest[j, :3, :3] @ R.from_euler(seq, angle).as_matrix()
            gg = h.fk(loc, d["world_transform"])
            wr = gg[:, ix[-1], :3, :3]
            speed = geo(wr[1:] @ wr[:-1].swapaxes(1, 2)).max()
            half = geo(wr[15:] @ wr[:-15].swapaxes(1, 2)).max()
            ex = (measure(h, loc, t)[0] - h.cap)[allj].max()
            tw = max(abs(humeral(h, loc, s)))
            bad = 0
            minimum = 0.0
            for i in ff:
                if surface:
                    signed = plane_cloud(L, surface, gg[i])
                    if signed < -0.002 and signed < min(0, plane_cloud(L, surface, g[i])) - 0.002:
                        minimum = min(minimum, signed)
                        bad += 1
            visible = {}
            for view, c in cams.items():
                fail = 0
                for i in np.flatnonzero(w == 0):
                    V = L @ gg[i, :, :3, :].transpose(0, 2, 1).reshape(-1, 3)
                    T = c["T_camera_cv_from_world"][i]
                    fx, fy, cx, cy = c["K_fx_fy_cx_cy"][i]
                    x, y, z = (V @ T[:3, :3].T + T[:3, 3]).T
                    fail += int(
                        min(
                            u.max()
                            for u in (
                                fx * x + cx * z,
                                (640 - cx) * z - fx * x,
                                fy * y + cy * z,
                                (360 - cy) * z - fy * y,
                                z - 0.015,
                            )
                        )
                        >= 0
                    )
                visible[view] = fail
            passed = (
                ex <= 0.075
                and tw <= 90.025
                and speed <= 7.01
                and half <= 72.01
                and not bad
                and not any(visible.values())
            )
            info = dict(
                contacts=windows,
                parked=spans(w == 0),
                transition=spans((w > 0) & (w < 1)),
                tested_frames=int(sum(w == 0)),
                protected=int(sum(w == 1)),
                unconfirmed_visibility=visible,
                width=width,
                park_rad=qbest.tolist(),
                waypoint_elbow=elbow,
                waypoint_shoulder=ba,
                setback=float(baseback),
                peak_limit_excess=float(ex),
                penetration_frames=bad,
                deepest_m=minimum,
                speed=float(speed),
                half=float(half),
            )
            if passed:
                break
        rep[s] = info
        ok = ok and passed
    summary = dict(key=k, frames=n, accepted=bool(ok), sides=rep)
    write(dest / "idle.json", summary)
    if ok:
        np.savez_compressed(dest / "worker.npz", **d)
        write(
            dest / "axes.json",
            dict(before=evaluate(h, orig), after=evaluate(h, loc), worker=sha(dest / "worker.npz")),
        )
    print(
        k,
        ok,
        [
            (
                s,
                [
                    (f, round(v, 2) if isinstance(v, float) else v)
                    for f, v in rr.items()
                    if f
                    in ("penetration_frames", "deepest_m", "speed", "half", "peak_limit_excess")
                ],
            )
            for s, rr in rep.items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    for k in sys.argv[1:]:
        optimize(k)
