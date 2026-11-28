"""Smooth elbow and shoulder on their fixed-length chains and audit every frame."""

from stability_select import *
from solve_hoi import rotation
from scipy.ndimage import maximum_filter1d
from surface_wrist import translate_wrist


def minimize_elbow(h, loc, side):
    g = fk(h, loc)
    cl, a, b, c = [
        h.idx(side + "_" + n) for n in ("Clavicle", "Upperarm", "Forearm", "Hand")
    ]
    C, A, B, W = [tensor(g[:, j, :3, 3]).double() for j in (cl, a, b, c)]

    def norm(v):
        return torch.linalg.vector_norm(v, dim=-1, keepdim=True)

    def normalized(v):
        return v / norm(v).clamp_min(1e-8)

    L1 = norm(B - A)
    L2 = norm(W - B)
    r0 = normalized(A - C)
    v = torch.zeros((len(g), 4), device="cuda", dtype=torch.float64, requires_grad=True)
    low = torch.zeros((1, 4), device="cuda", dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([v, low], lr=0.011)

    def calc():
        control = (v + low).tanh()
        arm = (rotation(control[:, :3] * 0.18) @ (A - C)[:, :, None])[:, :, 0] + C
        delta = W - arm
        D = norm(delta).clamp_min(1e-6)
        u = normalized(delta)
        x = (L1**2 - L2**2 + D**2) / (2 * D)
        height = (L1**2 - x**2).clamp_min(1e-10).sqrt()
        p = B - arm
        p = normalized(p - u * (p * u).sum(-1, keepdim=True))
        theta = control[:, 3:] * 0.65
        axis = p * theta.cos() + torch.cross(u, p, dim=-1) * theta.sin()
        return arm, arm + u * x + height * axis, torch.relu(D - L1 - L2 + 0.00005)

    def acc(p):
        return p[2:] + p[:-2] - 2 * p[1:-1]

    for it in range(480):
        aa, bb, reach = calc()
        ea = acc(bb) * 1000
        sa = acc(aa) * 1000
        loss = (
            ea.square().mean()
            + 0.60 * sa.square().mean()
            + 0.25 * ea.square().sum(1).topk(max(3, len(ea) // 20)).values.mean()
            + ((reach * 2000) ** 2).mean()
        )
        loss += (
            0.0005 * ((bb - B) * 1000).square().mean()
            + 0.001 * ((aa - A) * 1000).square().mean()
            + 0.008 * ((v[1:] - v[:-1]) * 8).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it == 260:
            opt.param_groups[0]["lr"] = 0.003
    aa, bb, _ = calc()
    aa = aa.detach().cpu().numpy()
    bb = bb.detach().cpu().numpy()
    c0, a0, b0, w0 = [x.cpu().numpy() for x in (C, A, B, W)]
    out = loc.copy()
    u0 = unit(a0 - c0)
    u1 = unit(aa - c0)
    cross = np.cross(u0, u1)
    rot = (
        Rotation.from_rotvec(
            unit(cross)
            * np.arctan2(np.linalg.norm(cross, axis=1), (u0 * u1).sum(1))[:, None]
        ).as_matrix()
        @ g[:, cl, :3, :3]
    )
    out[:, cl, :3, :3] = transpose(g[:, h.parents[cl], :3, :3]) @ rot
    n0 = np.cross(b0 - a0, w0 - b0)
    n1 = np.cross(bb - aa, w0 - bb)
    for j, u, vv in [(a, b0 - a0, bb - aa), (b, w0 - b0, w0 - bb)]:
        sr = basis(vv, n1) @ transpose(basis(u, n0)) @ g[:, j, :3, :3]
        out[:, j, :3, :3] = transpose(rot) @ sr
        rot = sr
    out[:, c, :3, :3] = transpose(rot) @ g[:, c, :3, :3]
    return out


def project(key):
    src = HERE / (key + "-" + SOURCES[key])
    out = HERE / (key + "-stable-window")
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
    baseline = evaluate(key, src, parts, table, samples)
    before = motion(h, orig, cs, parts)
    for win in ([6, 4, 2, 1] if "scratch" in key else [0]):
        if not win:
            # Both lid trajectories already passed the pad-contact test across the full phase.
            prev = HERE / (key + "-stable-grasp")
            loc = np.load(prev / "worker.npz")["local"]
            refs = json.loads((prev / "stability.json").read_text())["refs"]
        else:
            loc, refs = solve(
                h, orig, cs, parts, samples, min(win, 2), 1, 5, local_window=win
            )
        for side in sorted({c["side"][0].upper() for c in cs}):
            loc = minimize_elbow(h, loc, side)
        faces = []
        if "microwave" not in key:
            for c in cs:
                side = c["side"][0].upper()
                tri, M = parts[c["link"]]
                skin, _, _ = surface_skin(h, side, True)
                for i in range(2):
                    hand = Hand(h, side, loc, h.world, skin=skin)
                    points = np.concatenate(
                        [
                            hand.vertices(hand.local[i : i + 12]).cpu().numpy()
                            for i in range(0, len(M), 12)
                        ]
                    )
                    top, dep = distance(
                        (points - M[:, None, :3, 3]) @ M[:, :3, :3], tri
                    )
                    if i == 0:
                        dz = maximum_filter1d(
                            np.where(dep > 0.00008, top + 0.00012, 0), 3
                        )
                        loc = translate_wrist(
                            h, side, loc, h.world, M[:, :3, 2] * dz[:, None]
                        )
                faces.append(
                    dict(
                        inside_mm=float(dep.max() * 1000),
                        wrong_side_mm=float(
                            top[c["start"] : c["end_exclusive"]].max() * 1000
                        ),
                    )
                )
        data["local"] = loc
        np.savez_compressed(out / "worker.npz", **data)
        audit = evaluate(key, out, parts, table)
        after = motion(h, loc, cs, parts)
        report = dict(
            before=before,
            after=after,
            source_variant=SOURCES[key],
            surface_before=baseline,
            surface_after=audit,
            lids=faces,
            refs=refs,
            local_window=win,
        )
        (out / "stability.json").write_text(json.dumps(report, indent=2))
        print(
            key,
            win,
            "elbow",
            [round(a["elbow_acc"], 2) for a in after],
            audit,
            faces,
            flush=True,
        )
        if (
            audit["door_frames_over_2mm"] == 0
            and audit["skin_peak_mm"] <= baseline["skin_peak_mm"] + 0.8
            and audit["coat_peak_mm"] <= baseline["coat_peak_mm"] + 0.8
            and all(x["inside_mm"] <= 1 for x in faces)
            and all(
                y["all_three_pct"] + 0.1 >= x["all_three_pct"]
                for x, y in zip(baseline["rows"], audit["rows"])
            )
        ):
            return
    raise ValueError("review required")


if __name__ == "__main__":
    project(sys.argv[1])
