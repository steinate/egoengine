"""Screen object-relative grasps with native finger skin and the independent passive rig."""

from quality import *
from scipy.spatial import ConvexHull
from scipy.ndimage import gaussian_filter1d

KEY = "hang_the_cup_on_rack_left_arm"


def ease(t):
    t = np.clip(t, 0, 1)
    return t**3 * (10 - 15 * t + 6 * t * t)


def curves(h, seed, T, b, e, H, hold, style):
    a = ArmSkin(h, "L", seed["local"], seed["world_transform"], False)
    q = a.params().cpu().numpy()
    _, g = a.vertices(coef=a.coeff[:, :1])
    base = g[:, a.ids[a.js[3]]].cpu().numpy()
    t = np.arange(len(T))
    target = T @ H
    wt = ease((t - (b - 56)) / 41) * ease((e + 40 - t) / 40)
    # Reach with the open hand, then close around the initially stationary object.
    close = ease((t - (b - 22)) / 19) * ease((e + 18 - t) / 18)
    rot = Rotation.from_matrix(
        base[:, :3, :3].transpose(0, 2, 1) @ target[:, :3, :3]
    ).as_rotvec()
    wrist = base.copy()
    wrist[:, :3, :3] = (
        base[:, :3, :3] @ Rotation.from_rotvec(wt[:, None] * rot).as_matrix()
    )
    wrist[:, :3, 3] = (
        base[:, :3, 3] * (1 - wt[:, None]) + target[:, :3, 3] * wt[:, None]
    )
    wrist[:, 2, 3] += 0.04 * np.sin(np.pi * wt) ** 2
    openness = ease((t - (b - 46)) / 23) * ease((e + 26 - t) / 20)
    grasp = np.array(hold)
    opened = grasp.copy()
    opened[3:5] *= 0.3
    for j in range(5, 17, 3):
        opened[j + 1 : j + 3] *= 0.35
    fingers = q[:, 9:] * (1 - openness[:, None]) + openness[:, None] * (
        opened + (grasp - opened) * close[:, None]
    )
    return wrist, fingers


def export_probe(z, h, d, base, path, side="L"):
    a = ArmSkin(h, side, d["local"], d["world_transform"], dense=True)
    # 'base' is either empty (actual FK), or the candidate wrist targets for an ideal moving hand test.
    verts = []
    for i in range(0, len(d["local"]), 18):
        sl = slice(i, i + 18)
        p, g = a.vertices(sl)
        p = p.cpu().numpy()
        if base is not None:
            cur = g[:, a.ids[a.js[3]]].cpu().numpy()
            p = (p - cur[:, None, :3, 3]) @ cur[:, :3, :3] @ base[sl, :3, :3].transpose(
                0, 2, 1
            ) + base[sl, None, :3, 3]
        verts.append(p[:, : a.count])
    pts = np.concatenate(verts)
    result = {k: v for k, v in z.items() if not k.startswith(("after_", "before_"))}
    for j in a.js[3:]:
        name = h.short[j]
        v = pts[:, a.dom[: a.count] == j].astype(float)
        pos = v.mean(1)
        v -= pos[:, None]
        canonical = v[(int(z["b"]) + int(z["e"])) // 2]
        u, _, vh = np.linalg.svd(canonical.T @ v)
        u[:, :, -1] *= np.linalg.det(u @ vh)[:, None]
        result["after_g_" + name] = canonical[ConvexHull(canonical).vertices]
        result["after_pos_" + name] = pos
        result["after_rot_" + name] = (u @ vh).transpose(0, 2, 1)
    np.savez_compressed(path, **result)


def search(maximum):
    h = Human()
    dr = HERE / KEY
    out = dr / "search"
    out.mkdir(exist_ok=True)
    z = dict(np.load(RUN / "a1-hoi-refinement/three-task/cup-feedback/probe.npz"))
    seed = dict(np.load(dr / "worker.npz"))
    arm = ArmSkin(h, "L", seed["local"], seed["world_transform"], False)
    q = arm.params()
    lib = RUN / "a1-worker-contact/cup"
    options = {}
    for name in ["ranked", "optimized", "sectional", "feedback-options"]:
        for r in read(lib / (name + ".json"))[0]:
            options.setdefault(tuple(np.round(np.array(r["H"]).ravel(), 5)), r)
    rows = sorted(
        options.values(),
        key=lambda r: (
            not r.get("ideal_carry", {}).get("passed", False),
            r.get("optimized_cost", 3.0),
        ),
    )
    prepared = []
    for i, r in enumerate(rows[:maximum]):
        H = np.array(r["H"])
        hold = np.array(r["q"])
        wrist, f = curves(h, seed, z["T"], int(z["b"]), int(z["e"]), H, hold, "wrap")
        local = seed["local"].copy()
        qnew = q.clone()
        qnew[:, 9:] = tensor(f)
        local[:, arm.js[4:], :3, :3] = (
            arm.rotations(project_params(qnew))[:, 4:].cpu().numpy()
        )
        export_probe(
            z,
            h,
            dict(local=local, world_transform=seed["world_transform"]),
            wrist,
            out / f"{i:03d}.npz",
        )
        prepared.append(dict(i=i, prior=r.get("prior"), H=H.tolist(), q=hold.tolist()))
    write(out / "manifest.json", prepared)


if __name__ == "__main__":
    search(int(sys.argv[1]))
