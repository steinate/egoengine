"""Protect native contacts during retiming of the arm's redundant degrees of freedom."""

from stability_select import *
from scipy.ndimage import distance_transform_edt
from surface_wrist import translate_wrist


def planar(h, loc, parts, cs, quiet_shoulder=False):
    out = loc.copy()
    for c in cs:
        side = c["side"][0].upper()
        j, k, l = [h.idx(side + "_" + n) for n in ("Upperarm", "Forearm", "Hand")]
        g = fk(h, loc)
        A, E, W = [g[:, jj, :3, 3] for jj in (j, k, l)]
        M = parts[c["link"]][1]
        normal = M[:, :3, 2]
        n = len(M)
        t = np.arange(n)
        s, e = c["start"], c["end_exclusive"]
        wg = gate(np.minimum((t - s + 12) / 12, (e + 11 - t) / 12))[:, None]
        # A flat contact permits tangential adjustment while the three pads
        # preserve their signed distances to the face. Keep both bone lengths.
        if quiet_shoulder:
            cl = h.parents[j]
            out[:, cl, :3, :3] = rot_filter(loc[:, cl, :3, :3], 9)
            fixed = fk(h, out)
            oldA = A.copy()
            A = fixed[:, j, :3, 3]
            g[:, cl] = fixed[:, cl]
            length = np.linalg.norm(E - oldA, axis=1)[:, None]
        else:
            length = np.linalg.norm(E - A, axis=1)[:, None]
        elbow = A + unit(smooth(E, 6.0 if quiet_shoulder else 4.0) - A) * length
        elbow = A + unit(E * (1 - wg) + elbow * wg - A) * length
        axial = ((W - elbow) * normal).sum(1)[:, None]
        L = np.linalg.norm(W - E, axis=1)[:, None]
        radial = unit(W - elbow - normal * axial)
        wrist = (
            elbow + axial * normal + np.sqrt(np.maximum(0, L**2 - axial**2)) * radial
        )
        bad = (np.abs(axial[:, 0]) >= L[:, 0]) | (
            np.linalg.norm(wrist - W, axis=1) > 0.013
        )
        elbow[bad] = E[bad]
        wrist[bad] = W[bad]
        n0 = np.cross(E - A, W - E)
        n1 = np.cross(elbow - A, wrist - elbow)
        prev = g[:, h.parents[j], :3, :3]
        for bone, p0, p1 in [(j, E - A, elbow - A), (k, W - E, wrist - elbow)]:
            r = basis(p1, n1) @ transpose(basis(p0, n0)) @ g[:, bone, :3, :3]
            out[:, bone, :3, :3] = transpose(prev) @ r
            prev = r
        out[:, l, :3, :3] = transpose(prev) @ g[:, l, :3, :3]
    return out


def guard(key, final=False, residual=False):
    src = HERE / (key + "-" + SOURCES[key])
    out = HERE / (
        key
        + (
            "-stable-residual"
            if residual
            else "-stable-final" if final else "-stable-guard"
        )
    )
    out.mkdir(exist_ok=True)
    data = dict(np.load(src / "worker.npz"))
    orig = data["local"].copy()
    info = json.loads((src / "retarget.json").read_text())
    (out / "retarget.json").write_text(json.dumps(info))
    cs = info["contacts"]
    h = Human()
    h.world = data["world_transform"]
    parts, table, _ = geometry(key)
    samples = {}
    base = evaluate(key, src, parts, table, samples)
    t = np.arange(len(orig))
    micro = "microwave" in key
    candidate = HERE / (key + ("-stable-arm" if micro else "-stable-window"))
    loc = np.load(candidate / "worker.npz")["local"]
    if final and micro:
        from stability_project import minimize_elbow

        candidate = HERE / (key + "-stable-guard")
        prior = np.load(candidate / "worker.npz")["local"]
        loc = minimize_elbow(h, prior, "R")
    elif not micro:
        loc = planar(h, loc, parts, cs, final)
    if residual:
        from stability_residual import refine

        candidate = HERE / (key + "-stable-final")
        prior = np.load(candidate / "worker.npz")["local"]
        loc = refine(h, prior, cs, parts)
    start_pose = prior if ((final and micro) or residual) else orig
    ref = np.array(loc)
    weights = np.ones(len(t))
    sides = sorted({c["side"][0].upper() for c in cs})
    checks = {s: quick(h, orig, h.world, parts, table, key, s) for s in sides}
    limits = np.array([base["skin_peak_mm"] + 0.3, base["coat_peak_mm"] + 0.25, 1.65])
    for attempt in range(18):
        loc = ref.copy()
        for j in range(len(h.parents)):
            if not np.array_equal(start_pose[:, j], ref[:, j]):
                loc[:, j, :3, :3] = mix(
                    start_pose[:, j, :3, :3], ref[:, j, :3, :3], weights
                )
        data["local"] = loc
        np.savez_compressed(out / "worker.npz", **data)
        result = {}
        audit = evaluate(key, out, parts, table, result)
        faces = []
        bad = np.zeros(len(t), bool)
        for side in sides:
            bad |= (checks[side](loc, t) > limits).any(1)
        for c in cs:
            s, e = c["start"], c["end_exclusive"]
            side = c["side"][0].upper()
            bad[s:e] |= (samples[side, s].max(1) <= 0.003) & (
                result[side, s].max(1) > 0.003
            )
            if not micro:
                tri, M = parts[c["link"]]
                skin, _, _ = surface_skin(h, side, True)
                hand = Hand(h, side, loc, h.world, skin=skin)
                points = np.concatenate(
                    [
                        hand.vertices(hand.local[i : i + 12]).cpu().numpy()
                        for i in range(0, len(M), 12)
                    ]
                )
                top, dep = distance((points - M[:, None, :3, 3]) @ M[:, :3, :3], tri)
                bad |= dep > 0.00095
                bad[s:e] |= top[s:e] > 0.00095
                faces.append(
                    dict(
                        inside_mm=float(dep.max() * 1000),
                        wrong_side_mm=float(top[s:e].max() * 1000),
                    )
                )
        print(key, attempt, int(bad.sum()), round(weights.mean(), 2), flush=True)
        if not bad.any():
            break
        dist = distance_transform_edt(~bad)
        window = 1 - gate(dist / 14)
        weights = np.maximum(0, weights - 0.30 * window)
    else:
        raise ValueError("Unresolved geometry")
    before = motion(h, orig, cs, parts)
    after = motion(h, loc, cs, parts)
    report = dict(
        source_variant=SOURCES[key],
        candidate=candidate.name,
        original_fraction=float(np.mean(weights == 0)),
        mean_blend=float(weights.mean()),
        before=before,
        after=after,
        surface_before=base,
        surface_after=audit,
        lids=faces,
    )
    (out / "stability.json").write_text(json.dumps(report, indent=2))
    print(key, "FINAL", after, audit, flush=True)


if __name__ == "__main__":
    guard(sys.argv[1], "--final" in sys.argv, "--residual" in sys.argv)
