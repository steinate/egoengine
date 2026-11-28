"""Optimize the complete unloaded trajectory against the tabletop with fixed native contacts."""

from refit import *
import torch
from scipy.ndimage import gaussian_filter1d

torch.set_num_threads(1)


def ten(v):
    return torch.as_tensor(v, dtype=torch.float32)


def rotxyzv(v):
    x, y, z = v.unbind(-1)
    o = x * 0
    cross = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*x.shape, 3, 3)
    ang = torch.linalg.vector_norm(v, dim=-1)[..., None, None]
    return (
        torch.eye(3)
        + torch.sinc(ang / np.pi) * cross
        + 0.5 * torch.sinc(ang / (2 * np.pi)) ** 2 * (cross @ cross)
    )


def ax(v, i):
    return rotxyzv(v[..., None] * torch.eye(3)[i])


def build(q, par, links, rest):
    rot = [
        ax(q[:, 0], 0) @ ax(q[:, 1], 2),
        rotxyzv(q[:, 2:5]),
        ax(q[:, 5], 0) @ ax(q[:, 6], 1),
        ax(q[:, 7], 1) @ ax(q[:, 8], 0) @ ax(q[:, 9], 2),
    ]
    R = par[:, :3, :3]
    p = par[:, :3, 3]
    out = []
    for i in range(4):
        p = p + (R @ links[:, i, :, None]).squeeze(-1)
        R = R @ rest[i] @ rot[i]
        out.append(torch.cat([R, p[..., None]], -1))
    return torch.stack(out, 1)


def solve_side(k, h, d, g, s, info, sideinfo, baseline, geom, cams):
    orig = d["local"]
    l = baseline.copy()
    n = len(l)
    ids, _ = arm(h, l, g, s)
    joints = [
        i
        for i, nm in enumerate(h.names)
        if nm.startswith(s + "_")
        and any(
            x in nm
            for x in (
                "Clavicle",
                "Upperarm",
                "Forearm",
                "Hand",
                "Thumb",
                "Mid",
                "Ring",
                "Index",
                "Pinky",
            )
        )
    ]
    L = sparse.load_npz(root / (s + ".npz"))
    fingers = [h.idx(s + "_" + finger + str(i)) for finger in FINGERS for i in (1, 2, 3)]
    windows = info["contacts"]
    rest = np.array(sideinfo["park_rad"])
    width = int(sideinfo.get("width", 90))
    width = max(90, min(165, width))
    if k == "store_the_toothbrushes_part2" and s == "L":
        width = 112
    # Smooth motion to and from confirmed contact; select the nearest retained joint trajectory.
    w = weights(n, windows, bool(windows), width)
    ff = np.flatnonzero(w < 1)
    pp = np.flatnonzero(w == 0)
    if not len(ff):
        return l, info
    q0 = params(h, orig, ids)
    qr = rest + (q0 - rest) * w[:, None]
    # An elbow lift and retracted upper arm allow the hand to clear the table edge.
    qr[:, 5] = np.minimum(hi[5], qr[:, 5] + np.deg2rad(74) * 4 * w * (1 - w))
    l[:, ids, :3, :3] = h.rest[ids, :3, :3] @ mats(qr)
    l[w == 1] = baseline[w == 1]
    for j in fingers:
        seq = "XYZ" if h.names[j][-1] == "1" else "ZYX"
        target = np.zeros(3)
        target[2 if seq == "XYZ" else 0] = (-1 if s == "L" else 1) * np.deg2rad(
            12 if "Thumb" in h.names[j] else 18
        )
        old = euler(h.rest[j, :3, :3].T @ orig[:, j, :3, :3], seq)
        wf = w
        if k == "store_the_toothbrushes_part2" and s == "L" and j == h.idx("L_Thumb1"):
            wf = np.maximum(w, weights(n, [(135, 395)], True, 95))
        l[ff, j, :3, :3] = (
            h.rest[j, :3, :3]
            @ Rotation.from_euler(seq, (target + (old - target) * wf[:, None])[ff]).as_matrix()
        )
    G = h.fk(l, d["world_transform"])
    G0 = h.fk(orig, d["world_transform"])
    eq, top = geom
    # Represent each native surface vertex as the weighted sum of its four varying ancestor transforms.
    ancestor = np.full(len(h.names), 4)
    for j, p in enumerate(h.parents):
        if j in ids:
            ancestor[j] = ids.index(j)
        elif p >= 0:
            ancestor[j] = ancestor[p]

    def contributions(ii, frames):
        ls = L[ii]
        X = G[frames, :, :3, :].transpose(0, 1, 3, 2).reshape(len(frames), -1, 3)
        out = []
        constant = 0
        for b in range(5):
            cols = np.repeat(ancestor == b, 4)
            M = ls[:, cols]
            P = (
                (M @ X[:, cols].transpose(1, 0, 2).reshape(sum(cols), -1))
                .reshape(len(ii), len(frames), 3)
                .transpose(1, 0, 2)
            )
            if b == 4:
                constant = P
                continue
            mass = np.asarray(M[:, 3::4].sum(1)).ravel()
            B = G[frames, ids[b]]
            V = (P - B[:, :3, 3][:, None] * mass[None, :, None]) @ B[:, :3, :3]
            out.append(
                np.concatenate(
                    [V, np.broadcast_to(mass[None, :, None], (len(frames), len(ii), 1))], 2
                )
            )
        return ten(np.stack(out, 1)), ten(constant)

    vlim = ten(lo)
    vmax = ten(hi)
    bone = ten(h.rest[ids[2], :3, 3])
    bone /= bone.norm()
    steps = np.unique(
        np.r_[
            np.arange(
                0,
                n,
                1 if k in ("store_the_toothbrushes_part2", "flip_the_package_on_conveyor") else 3,
            ),
            np.flatnonzero(np.diff((w == 1).astype(int))) + 1,
            n - 1,
        ]
    )
    ns = len(steps)
    # Cubic-like smoothness is applied to absolute motion in native/log coordinates; the per-frame fit respects holds.
    samples = np.unique(np.linspace(0, L.shape[0] - 1, 80).astype(int))
    frames = steps
    Qt = ten(qr[frames])
    wt = ten(w[frames])
    active = wt < 1
    params_t = torch.nn.Parameter(Qt.clone())
    B = ten(g[frames, h.parents[ids[0]]])
    links = ten(l[frames][:, ids][:, :, :3, 3])
    native = ten(h.rest[ids, :3, :3])
    planes = ten(np.vstack([np.c_[eq[:, :2], np.zeros(len(eq)), eq[:, 2]], [0, 0, 1, -top]]))
    prior_gap = np.array([min(0, plane_cloud(L, geom, G0[i])) for i in frames])
    target = ten(prior_gap + (0.014 if k == "flip_the_package_on_conveyor" else 0.007))
    lag = 15 if k in ("store_the_toothbrushes_part2", "flip_the_package_on_conveyor") else 5
    dt = ten(np.diff(steps))
    Ridx = np.arange(ns - 5)

    def report_fn(q):
        l[ff[:, None], ids, :3, :3] = h.rest[ids, :3, :3] @ mats(q[ff])
        gg = h.fk(l, d["world_transform"])
        wr = gg[:, ids[3], :3, :3]
        sc = (measure(h, l, np.arange(n) / 30)[0] - h.cap)[ids + fingers]
        sp = geo(wr[1:] @ wr[:-1].swapaxes(1, 2)).max()
        half = geo(wr[15:] @ wr[:-15].swapaxes(1, 2)).max()
        tw = max(abs(humeral(h, l, s)))
        bad = 0
        minimum = 0
        worst = []
        for i in ff:
            V = L @ gg[i, :, :3, :].transpose(0, 2, 1).reshape(-1, 3)
            dist = np.c_[V[:, :2] @ eq[:, :2].T + eq[:, 2], V[:, 2] - top].max(1)
            if dist.min() < -0.0005:
                allowed = min(0.0, plane_cloud(L, geom, G0[i]))
                if dist.min() < allowed - 0.001:
                    bad += 1
                    minimum = min(minimum, dist.min() - allowed)
                    worst.append(int(dist.argmin()))
        vis = {}
        drops = []
        for view, c in cams.items():
            badv = 0
            for i in pp:
                V = L @ gg[i, :, :3, :].transpose(0, 2, 1).reshape(-1, 3)
                T = c["T_camera_cv_from_world"][i]
                fx, fy, cx, cy = c["K_fx_fy_cx_cy"][i]
                x, y, z = (V @ T[:3, :3].T + T[:3, 3]).T
                badv += int(
                    min(
                        a.max()
                        for a in (
                            fx * x + cx * z,
                            (640 - cx) * z - fx * x,
                            fy * y + cy * z,
                            (360 - cy) * z - fy * y,
                            z - 0.015,
                        )
                    )
                    >= 0
                )
            vis[view] = badv
        excess = float(sc.max())
        axex = max(a["max_excess_deg"] for a in evaluate(h, l).values())
        status = (
            not bad
            and not any(vis.values())
            and excess <= 0.080
            and tw <= 90.025
            and sp <= 7.01
            and half <= 72.01
            and axex <= 0.1
        )
        return (
            status,
            dict(
                contacts=windows,
                parked=spans(w == 0),
                transition=spans((w > 0) & (w < 1)),
                tested_frames=int(sum(w == 0)),
                protected=int(sum(w == 1)),
                unconfirmed_visibility=vis,
                width=width,
                park_rad=rest.tolist(),
                peak_limit_excess=excess,
                penetration_frames=bad,
                deepest_m=float(minimum),
                speed=float(sp),
                half=float(half),
                twist=float(tw),
                axes=float(axex),
            ),
            worst,
        )

    # Collision distances use the raw vertex distribution. Add exact worst vertices in subsequent rounds.
    for round_no in range(6):
        coeff, const = contributions(samples, frames)
        optim = torch.optim.Adam([params_t], lr=0.022 if round_no == 0 else 0.008)
        for it in range(210 if round_no == 0 else 110):
            mask = (1 - wt).clamp(0, 1)[:, None]
            weight = torch.minimum(mask * 9, torch.ones_like(mask))
            q = Qt + (params_t - Qt) * weight
            q = torch.maximum(vlim, torch.minimum(vmax, q))
            M = build(q, B, links, native)
            vertices = (coeff @ M.transpose(-1, -2)).sum(1) + const
            gap = (vertices @ planes[:, :3].T + planes[:, 3]).amax(-1).amin(-1)
            pen = torch.relu(target - gap) * active
            # Penalize each local joint rate and the total wrist angular rate over both time scales.
            rr = M[:, -1, :, :3]
            speed = torch.linalg.matrix_norm(rr[1:] - rr[:-1]) / dt
            half = (
                torch.linalg.matrix_norm(rr[lag:] - rr[:-lag])
                / ten(np.maximum(1, steps[lag:] - steps[:-lag]))
                * 15
            )
            angle = q[:, 2:5].norm(dim=1)
            tw = 2 * torch.atan2(
                q[:, 2:5] @ bone * torch.sinc(angle / (2 * np.pi)) * 0.5, torch.cos(angle * 0.5)
            )
            qspeed = (q[1:] - q[:-1]) / dt[:, None]
            localrot = [
                ax(q[:, 0], 0) @ ax(q[:, 1], 2),
                rotxyzv(q[:, 2:5]),
                ax(q[:, 5], 0) @ ax(q[:, 6], 1),
                ax(q[:, 7], 1) @ ax(q[:, 8], 0) @ ax(q[:, 9], 2),
            ]
            loss = (
                pen.square().sum() * 22000
                + torch.relu(speed - 0.136).square().sum() * 250
                + torch.relu(half - 1.57).square().sum() * 200
            )
            for Rj, j in zip(localrot, ids):
                limit = 2 * np.sqrt(2) * np.sin(np.deg2rad(h.cap[j, 2] * 0.95) * 0.5)
                halfj = (
                    torch.linalg.matrix_norm(Rj[lag:] - Rj[:-lag])
                    / ten(np.maximum(1, steps[lag:] - steps[:-lag]))
                    * 15
                )
                rjrate = torch.linalg.matrix_norm(Rj[1:] - Rj[:-1]) / dt
                steplimit = 2 * np.sqrt(2) * np.sin(np.deg2rad(h.cap[j, 1] * 0.95) * 0.5)
                loss += (
                    torch.relu(halfj - limit).square().sum() * 270
                    + torch.relu(rjrate - steplimit).square().sum() * 1800
                )
            loss += (
                torch.relu(tw.abs() - 1.53).square().sum() * 180
                + torch.relu(angle - 2.65).square().sum() * 140
            )
            loss += (
                ((q - Qt) ** 2).sum() * 0.008
                + (qspeed**2).sum() * 0.4
                + ((qspeed[1:] - qspeed[:-1]) ** 2).sum() * 30
            )
            optim.zero_grad()
            loss.backward()
            optim.step()
        qsel = q.detach().numpy()
        correction = qsel - qr[frames]
        qfull = np.stack([np.interp(np.arange(n), frames, c) for c in correction.T], 1) + qr
        qfull = np.clip(qfull, lo, hi)
        ok, report, worst = report_fn(qfull)
        if ok:
            break
        print(
            "ITER",
            k,
            s,
            round_no,
            report["penetration_frames"],
            round(report["peak_limit_excess"], 2),
            round(report["half"], 2),
            report["unconfirmed_visibility"],
            flush=True,
        )
        samples = np.unique(np.r_[samples, worst]).astype(int)
    return l, report


def main(k):
    dr = root / "trial" / k
    s0 = root / "final" / k
    cfg = read(reg / k / "config.json")
    meta = cfg["views"][cfg["default_view"]]["input"]
    qa = read(dr / "idle.json")
    if qa["accepted"]:
        return
    h = Rig(run)
    d = dict(np.load(reg / k / "worker.npz"))
    g = h.fk(d["local"], d["world_transform"])
    surface = table(meta)
    if surface is None:
        return
    baseline = (
        dict(np.load(s0 / "worker.npz"))["local"]
        if (s0 / "worker.npz").is_file()
        else d["local"].copy()
    )
    prev = read(s0 / "idle.json")
    cams = {
        v: dict(np.load(reg / k / "views" / v / "extrinsics.npz"))
        for v, r in cfg["views"].items()
        if v == "eyes" or (v == "tasks" and not r["input"].get("full_body"))
    }
    reps = {}
    for s in "LR":
        if not qa["sides"][s]["parked"] and not qa["sides"][s]["transition"]:
            reps[s] = qa["sides"][s]
            continue
        baseline, rep = solve_side(
            k, h, d, g, s, prev["sides"][s], qa["sides"][s], baseline, surface, cams
        )
        reps[s] = rep
    out = root / "relaxed" / k
    out.mkdir(exist_ok=True, parents=True)
    ok = all(
        not v.get("penetration_frames", 0)
        and not any(v.get("unconfirmed_visibility", {}).values())
        and v.get("peak_limit_excess", 0) <= 0.080
        and v.get("speed", 0) <= 7.01
        and v.get("half", 0) <= 72.01
        and v.get("twist", 0) <= 90.025
        for v in reps.values()
    )
    write(out / "idle.json", dict(key=k, frames=len(baseline), sides=reps, accepted=ok))
    d["local"] = baseline
    np.savez_compressed(out / "worker.npz", **d)
    write(
        out / "axes.json",
        dict(
            before=evaluate(h, np.load(reg / k / "worker.npz")["local"]),
            after=evaluate(h, baseline),
            worker=sha(out / "worker.npz"),
        ),
    )
    print("RELAXED", k, ok, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
