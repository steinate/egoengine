"""Thread index and middle fingers through the actual scanned mug handle, then load its underside."""

from power_grasp import *
from scipy.spatial.transform import Rotation


def path_for_hook(h, seed, T, b, e, H, f, side_sign):
    a = ArmSkin(h, "L", seed["local"], seed["world_transform"], False)
    oldq = a.params().cpu().numpy()
    _, g = a.vertices(coef=a.coeff[:, :1])
    ori = g[:, a.ids[a.js[3]]].cpu().numpy()
    t = np.arange(len(T))
    u = ease((t - (b - 82)) / 43)
    v = ease((t - (b - 39)) / 33)
    release = ease((t - e) / 32)
    pose = T @ H
    pre = np.zeros((len(t), 3))
    pre[:, 0] = -side_sign * 0.120 * (1 - v + release)
    pre[:, 1] = -0.006 * (1 - v + release)
    targ = pose[:, :3, 3] + np.einsum("fij,fj->fi", T[:, :3, :3], pre)
    blend = u * (1 - ease((t - e - 24) / 26))
    wrist = ori.copy()
    wrist[:, :3, 3] = ori[:, :3, 3] * (1 - blend[:, None]) + targ * blend[:, None]
    delta = Rotation.from_matrix(
        ori[:, :3, :3].transpose(0, 2, 1) @ pose[:, :3, :3]
    ).as_rotvec()
    wrist[:, :3, :3] = (
        ori[:, :3, :3] @ Rotation.from_rotvec(blend[:, None] * delta).as_matrix()
    )
    fingers = oldq[:, 9:] * (1 - blend[:, None]) + f * blend[:, None]
    return wrist, fingers


def plan():
    h = Human()
    dr = HERE / KEY
    out = dr / "hook"
    out.mkdir(exist_ok=True)
    seed = dict(np.load(dr / "worker.npz"))
    z = dict(np.load(RUN / "a1-hoi-refinement/three-task/cup-feedback/probe.npz"))
    b = int(z["b"])
    e = int(z["e"])
    K = 32
    field, lo, hi, T = object_data(KEY)["oo3d_object1"]
    arr = np.repeat(seed["local"][b : b + 1], K, axis=0)
    a = ArmSkin(h, "L", arr, seed["world_transform"], True)
    qs = a.params()
    ids = [a.js[i] for i in (3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15)]
    rng = np.random.default_rng(354)
    sel = np.r_[np.arange(5), rng.choice(np.arange(5, a.count), 550, replace=False)]
    # Linear blend skinning also supports exact centroids with averaged skinning coefficients.
    cf = torch.cat(
        [
            torch.stack([a.coeff[:, a.dom == j].mean(1) for j in ids], 1),
            a.coeff[:, sel],
        ],
        1,
    ).contiguous()
    targets = []
    signs = []
    starts = []
    for i in range(K):
        sign = 1 if i % 2 else -1
        signs.append(sign)
        yoff = ((i // 2) % 4 - 1.5) * 0.0025
        zoff = ((i // 8) % 2 - 0.5) * 0.006
        # Anatomical segment centroids, in metric cup space. Index and middle lie through the hole.
        p = np.array(
            [
                [-0.064, 0.016, 0.073],
                [-0.020, 0.057, 0.053],
                [0.000, 0.064, 0.044],
                [-0.030, 0.029, 0.041],
                [-0.002, 0.031, 0.037],
                [0.015, 0.033, 0.041],
                [-0.031, 0.006, 0.050],
                [-0.002, 0.006, 0.038],
                [0.016, 0.014, 0.036],
                [-0.005, -0.010, 0.047],
                [0.011, -0.005, 0.046],
            ]
        )
        p[:, 0] *= sign
        p[:, 1] += yoff
        p[:, 2] += zoff
        targets.append(p)
        starts.append(np.clip(IDLE + rng.normal(0, 0.15, 17), FINGER_LOW, FINGER_HIGH))
    target = tensor(np.stack(targets))
    f = tensor(np.stack(starts)).requires_grad_()
    v, g = a.vertices(q=project_params(torch.cat([qs[:, :9], f.detach()], 1)), coef=cf)
    wi = a.ids[a.js[3]]
    wr = g[:, wi]
    initial = ((v - wr[:, None, :3, 3]) @ wr[:, :3, :3])[:, : len(ids)]
    A = initial - initial.mean(1, keepdim=True)
    B = target - target.mean(1, keepdim=True)
    u, _, vh = torch.linalg.svd(A.transpose(1, 2) @ B)
    u[:, :, -1] *= torch.linalg.det(u @ vh)[:, None]
    baseRot = (u @ vh).transpose(1, 2)
    xyz = (
        (target.mean(1) - (baseRot @ initial.mean(1)[..., None])[..., 0])
        .detach()
        .requires_grad_()
    )
    extra = torch.zeros((K, 3), device="cuda", requires_grad=True)
    shape = (field, lo, hi, tensor(np.repeat(np.eye(4)[None], K, axis=0)))
    weights = tensor([0.12, 0.5, 1.0, 0.2, 1.5, 1.0, 0.2, 1.2, 1.0, 0.25, 0.3])
    opt = torch.optim.Adam(
        [{"params": [f, extra], "lr": 0.026}, {"params": [xyz], "lr": 0.0015}]
    )
    for it in range(500):
        if it == 330:
            for pg in opt.param_groups:
                pg["lr"] *= 0.4
        qs1 = project_params(torch.cat([qs[:, :9], f], 1))
        v, g = a.vertices(q=qs1, coef=cf)
        wr = g[:, wi]
        p = (v - wr[:, None, :3, 3]) @ wr[:, :3, :3]
        rot = rotation(extra) @ baseRot
        pts = p @ rot.transpose(1, 2) + xyz[:, None]
        score = 40 * ((pts[:, : len(ids)] - target).square().sum(2) * weights).mean(1)
        poly = pts[:, len(ids) :]
        ds = sdf(poly, shape)
        score += 120 * F.relu(-0.001 - ds).amax(1).square() + 10 * F.relu(
            -0.001 - ds
        ).square().mean(1)
        # The transverse insertion must also fit through the hole with pre-shaped fingers.
        offset = tensor(signs)[:, None, None] * tensor([1.0, 0, 0])
        for dist in (0.013, 0.030, 0.056):
            sd = sdf(poly - offset * dist, shape)
            score += 16 * F.relu(0.001 - sd).amax(1).square()
        opt.zero_grad()
        score.sum().backward()
        opt.step()
        with torch.no_grad():
            f.copy_(project_params(torch.cat([qs[:, :9], f], 1))[:, 9:])
    order = score.detach().cpu().numpy().argsort()
    man = []
    for j in order[:20]:
        H = np.eye(4)
        H[:3, :3] = rot[j].detach().cpu().numpy()
        H[:3, 3] = xyz[j].detach().cpu().numpy()
        f0 = f[j].detach().cpu().numpy()
        wrist, fingers = path_for_hook(h, seed, z["T"], b, e, H, f0, signs[j])
        aa = ArmSkin(h, "L", seed["local"], seed["world_transform"], False)
        full = aa.params()
        full[:, 9:] = tensor(fingers)
        local = seed["local"].copy()
        local[:, aa.js[4:], :3, :3] = (
            aa.rotations(project_params(full))[:, 4:].cpu().numpy()
        )
        export_probe(
            z,
            h,
            dict(local=local, world_transform=seed["world_transform"]),
            wrist,
            out / f"{j:03d}.npz",
        )
        man.append(
            dict(
                i=int(j),
                sign=signs[j],
                H=H.tolist(),
                q=f0.tolist(),
                score=float(score[j].detach()),
            )
        )
    write(out / "manifest.json", man)


if __name__ == "__main__":
    plan()
