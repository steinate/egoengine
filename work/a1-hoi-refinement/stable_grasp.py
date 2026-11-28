"""Stabilize Worker arms on the original clock with a grip in each link's frame."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from surface_audit import evaluate
from surface_fit import HERE, geometry, Human, Hand, surface_skin
from lid_contact import distance

SOURCES = {
    "open_the_microwave_from_scratch": "surface-grip",
    "open_the_microwave_right_arm_part1": "surface-grip",
    "close_the_package": "surface-pads",
    "close_the_pot": "surface-top",
}


def fk(h, loc):
    g = loc.copy()
    for j, parent in enumerate(h.parents):
        g[:, j] = (h.world if parent < 0 else g[:, parent]) @ loc[:, j]
    return g


def smooth(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def rot_filter(m, sigma):
    q = Rotation.from_matrix(m).as_quat()
    s = np.cumprod(np.r_[1, np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1)])
    return Rotation.from_quat(smooth(q * s[:, None], sigma)).as_matrix()


def mix(a, b, w):
    vec = Rotation.from_matrix(a.transpose(0, 2, 1) @ b).as_rotvec()
    return a @ Rotation.from_rotvec(w[:, None] * vec).as_matrix()


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def basis(direction, normal):
    u = unit(direction)
    v = unit(np.cross(normal, u))
    return np.stack((u, v, np.cross(u, v)), axis=-1)


def transpose(r):
    return r.swapaxes(-1, -2)


def gate(t):
    t = np.clip(t, 0, 1)
    return t**3 * (10 + t * (-15 + 6 * t))


def solve(
    h,
    local,
    contacts,
    parts,
    samples,
    sigma,
    fraction,
    transition,
    anchors=None,
    articulate=False,
    local_window=0,
):
    out = local.copy()
    N = len(out)
    t = np.arange(N)
    refs = []
    for side in ("L", "R"):
        shoulder, elbow, wrist = [
            h.idx(side + "_" + n) for n in ("Upperarm", "Forearm", "Hand")
        ]
        fingers = [h.idx(side + "_" + n + str(i)) for n in h.fingers for i in (1, 2, 3)]
        g = fk(h, local)
        a, b, c = [g[:, j, :3, 3] for j in (shoulder, elbow, wrist)]
        W = g[:, wrist, :3, :3]
        target = smooth(c, sigma)
        orient = rot_filter(W, sigma)
        angle = {j: rot_filter(local[:, j, :3, :3], sigma) for j in fingers}
        for r in contacts:
            if r["side"][0].upper() != side:
                continue
            start, end = r["start"], r["end_exclusive"]
            M = parts[r["link"]][1]
            R = M[:, :3, :3]
            pos = M[:, :3, 3]
            rel = (transpose(R) @ (c - pos)[:, :, None])[:, :, 0]
            relR = transpose(R) @ W
            # A representative native pose must already put the three pads on the feature.
            gaps = np.nan_to_num(samples[side, start], posinf=0.1).max(1)
            idx = np.arange(start, end)
            scores = np.minimum(gaps, 0.1) * 1000
            center = np.median(rel[idx], axis=0)
            scores += 0.06 * np.linalg.norm(rel[idx] - center, axis=1) * 1000
            ref = int(idx[np.argmin(scores)])
            if anchors is not None:
                ref = anchors.get(start, ref)
            refs.append(ref)
            locked = (R @ rel[ref, :, None])[:, :, 0] + pos
            lockR = R @ relR[ref]
            w = (
                gate(
                    np.minimum(
                        (t - start + transition) / transition,
                        (end - 1 + transition - t) / transition,
                    )
                )
                * fraction
            )
            if local_window:
                index = np.clip(t, start, end - 1)
                locked = (R @ smooth(rel[index], local_window)[:, :, None])[
                    :, :, 0
                ] + pos
                lockR = R @ rot_filter(relR[index], local_window)
            # Preserve the original approach path at stage boundaries when only partially locking.
            target = target * (1 - w[:, None]) + locked * w[:, None]
            orient = mix(orient, lockR, w)
            for j in fingers:
                f = (
                    rot_filter(local[index, j, :3, :3], local_window)
                    if local_window
                    else np.broadcast_to(local[ref, j, :3, :3], (N, 3, 3))
                )
                angle[j] = mix(angle[j], f, w)
        for j in fingers:
            out[:, j, :3, :3] = angle[j]
        # Fix rotation about the shoulder-to-wrist axis via a slowly varying elbow direction.
        u = unit(c - a)
        pole = unit((b - a) - u * ((b - a) * u).sum(1)[:, None])
        pref = smooth(pole, 3.5 * sigma)
        clav = h.parents[shoulder]
        out[:, clav, :3, :3] = rot_filter(local[:, clav, :3, :3], sigma)
        gg = fk(h, out)
        a1 = gg[:, shoulder, :3, 3]
        u1 = unit(target - a1)
        pole1 = unit(pref - u1 * (pref * u1).sum(1)[:, None])
        l1 = np.linalg.norm(b - a, axis=1)
        l2 = np.linalg.norm(c - b, axis=1)
        reach = np.clip(
            np.linalg.norm(target - a1, axis=1),
            np.abs(l1 - l2) + 0.00001,
            l1 + l2 - 0.00001,
        )
        axial = (l1 * l1 - l2 * l2 + reach * reach) / (2 * reach)
        b1 = (
            a1
            + axial[:, None] * u1
            + np.sqrt(np.maximum(0, l1 * l1 - axial * axial))[:, None] * pole1
        )
        c1 = a1 + reach[:, None] * u1
        if articulate:
            cv = gg[:, clav, :3, 3]
            cl = np.linalg.norm(cv - a1, axis=1)
            wanted = smooth(b1, 6)
            # Project the smoothed elbow onto the forearm sphere. The clavicle
            # then supplies a small remaining degree of freedom for the shoulder.
            for gain in (0.25, 0.50, 0.75, 1.0):
                eb = c1 + l2[:, None] * unit((1 - gain) * b1 + gain * wanted - c1)
                ce = eb - cv
                d = np.linalg.norm(ce, axis=1)
                ax = unit(ce)
                z = (cl * cl - l1 * l1 + d * d) / (2 * np.maximum(d, 1e-7))
                free = a1 - cv
                AA = (
                    cv
                    + z[:, None] * ax
                    + np.sqrt(np.maximum(0, cl * cl - z * z))[:, None]
                    * unit(free - ax * (free * ax).sum(1)[:, None])
                )
                feasible = (np.abs(z) < cl - 0.000001) & (
                    np.linalg.norm(AA - a1, axis=1) < 0.019
                )
                if gain == 0.25:
                    chosen_b, chosen_a = b1.copy(), a1.copy()
                chosen_b[feasible] = eb[feasible]
                chosen_a[feasible] = AA[feasible]
            olddir = unit(a1 - cv)
            newdir = unit(chosen_a - cv)
            cross = np.cross(olddir, newdir)
            swing = Rotation.from_rotvec(
                unit(cross)
                * np.arctan2(np.linalg.norm(cross, axis=1), (olddir * newdir).sum(1))[
                    :, None
                ]
            ).as_matrix()
            gg[:, clav, :3, :3] = swing @ gg[:, clav, :3, :3]
            out[:, clav, :3, :3] = (
                transpose(gg[:, h.parents[clav], :3, :3]) @ gg[:, clav, :3, :3]
            )
            b1, a1 = chosen_b, chosen_a
        n0 = np.cross(b - a, c - b)
        n1 = np.cross(b1 - a1, c1 - b1)
        for j, old, new in [(shoulder, b - a, b1 - a1), (elbow, c - b, c1 - b1)]:
            twist = transpose(basis(old, n0)) @ g[:, j, :3, :3]
            rs = basis(new, n1) @ rot_filter(twist, 2 * sigma)
            out[:, j, :3, :3] = transpose(gg[:, h.parents[j], :3, :3]) @ rs
            gg[:, j, :3, :3] = rs
        out[:, wrist, :3, :3] = transpose(gg[:, elbow, :3, :3]) @ orient
        for j, name in enumerate(h.short):
            if name.startswith(side + "_") and (
                "armTwist" in name or "ElbowShare" in name
            ):
                out[:, j, :3, :3] = rot_filter(local[:, j, :3, :3], sigma)
    return out, refs


def motion(h, local, contacts, parts):
    g = fk(h, local)
    ret = []
    for r in contacts:
        idx = slice(r["start"], r["end_exclusive"])
        side = r["side"][0].upper()
        js = [
            h.idx(side + "_" + n)
            for n in ("Forearm", "Hand", "Index1", "Mid1", "Ring1")
        ]
        link = parts[r["link"]][1][idx]
        w = g[idx, js[1]]
        pos = (transpose(link[:, :3, :3]) @ (w[:, :3, 3] - link[:, :3, 3])[:, :, None])[
            :, :, 0
        ]
        rs = transpose(link[:, :3, :3]) @ w[:, :3, :3]

        def angular(m):
            d = Rotation.from_matrix(transpose(m[:-1]) @ m[1:]).as_rotvec()
            return float(
                np.percentile(
                    np.linalg.norm(np.diff(d, axis=0), axis=1) * 180 / np.pi, 95
                )
            )

        def pos_acc(p):
            return float(
                np.percentile(
                    np.linalg.norm(np.diff(p, n=2, axis=0), axis=1) * 1000, 95
                )
            )

        ret.append(
            dict(
                start=r["start"],
                end=r["end_exclusive"],
                side=side,
                elbow_acc=pos_acc(g[idx, js[0], :3, 3]),
                wrist_acc=pos_acc(pos),
                wrist_rot_acc=angular(rs),
                finger_rot_acc=max(angular(local[idx, j, :3, :3]) for j in js[2:]),
                wrist_excursion_mm=float(
                    np.max(np.linalg.norm(pos - np.median(pos, axis=0), axis=1)) * 1000
                ),
            )
        )
    return ret


def run(key, candidate_only=False):
    src = HERE / (key + "-" + SOURCES[key])
    out = HERE / (key + "-stable-grasp")
    out.mkdir(exist_ok=True)
    data = dict(np.load(src / "worker.npz"))
    orig = data["local"].copy()
    info = json.loads((src / "retarget.json").read_text())
    cs = info["contacts"]
    h = Human()
    h.world = data["world_transform"]
    parts, table, _ = geometry(key)
    samples = {}
    baseline = evaluate(key, src, parts, table, samples)
    before = motion(h, orig, cs, parts)
    print("baseline", before, flush=True)
    (out / "retarget.json").write_text(json.dumps(info))
    for sigma, fraction, transition in [(5, 1, 20), (3, 1, 12), (2, 1, 8), (1, 1, 5)]:
        loc, refs = solve(h, orig, cs, parts, samples, sigma, fraction, transition)
        data["local"] = loc
        np.savez_compressed(out / "worker.npz", **data)
        audit = evaluate(key, out, parts, table)
        falls = []
        for r in cs if "microwave" not in key else []:
            tri, M = parts[r["link"]]
            side = r["side"][0].upper()
            full, _, _ = surface_skin(h, side, True)
            hand = Hand(h, side, loc, h.world, skin=full)
            p = np.concatenate(
                [
                    hand.vertices(hand.local[i : i + 12]).cpu().numpy()
                    for i in range(0, len(M), 12)
                ]
            )
            top, depth = distance((p - M[:, None, :3, 3]) @ M[:, :3, :3], tri)
            falls.append(
                dict(
                    inside_mm=float(depth.max() * 1000),
                    wrong_side_mm=float(
                        top[r["start"] : r["end_exclusive"]].max() * 1000
                    ),
                )
            )
        stable = motion(h, loc, cs, parts)
        report = dict(
            before=before,
            after=stable,
            source_variant=SOURCES[key],
            settings=[sigma, fraction, transition],
            refs=refs,
            surface_before=baseline,
            surface_after=audit,
            lids=falls,
        )
        (out / "stability.json").write_text(json.dumps(report, indent=2))
        print(
            key,
            sigma,
            "contact",
            [
                (x["all_three_pct"], y["all_three_pct"])
                for x, y in zip(baseline["rows"], audit["rows"])
            ],
            "skin",
            audit["skin_peak_mm"],
            "door",
            audit["door_envelope_mm"],
            "coat",
            audit["coat_peak_mm"],
            "lids",
            falls,
            flush=True,
        )
        if (
            audit["door_frames_over_2mm"] == 0
            and all(x["inside_mm"] <= 1 and x["wrong_side_mm"] <= 1 for x in falls)
            and audit["skin_peak_mm"] <= baseline["skin_peak_mm"] + 1.0
            and audit["coat_peak_mm"] <= baseline["coat_peak_mm"] + 1.0
            and all(
                y["all_three_pct"] + 0.1 >= x["all_three_pct"]
                for x, y in zip(baseline["rows"], audit["rows"])
            )
        ):
            return
    if not candidate_only:
        raise RuntimeError(f"No accepted trajectory for {key}")


if __name__ == "__main__":
    run(sys.argv[1], "--candidate-only" in sys.argv)
