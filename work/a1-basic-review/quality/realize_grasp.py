"""Fit the selected object-relative motion to the bounded full Worker arm before testing it again."""

from fit import *
from cup_search import *
from stabilize import smoothed


def realize(h, seed, W, F, side="L", scene_fit=None, hold=slice(114, 329)):
    a = ArmSkin(h, side, seed["local"], seed["world_transform"], True)
    n = len(W)
    init = project_params(a.params())
    f = tensor(F)
    init[:, :9] = tensor(
        gaussian_filter1d(init[:, :9].cpu().numpy(), 2, axis=0, mode="nearest")
    )
    q = init[:, :9].clone().requires_grad_(True)
    w = tensor(W)
    target = w[:, None, :3, 3]
    opt = torch.optim.Adam([q], lr=0.028)
    wi = a.ids[a.js[3]]
    coef = a.coeff[:, :5].contiguous()
    fit = scene_fit if scene_fit is not None else read(LAYOUT / KEY / "fit.json")
    for i in range(550):
        if i in [280, 460]:
            opt.param_groups[0]["lr"] *= 0.4
        pp = project_params(torch.cat([q, f], 1))
        skin, g = a.vertices(q=pp, coef=coef)
        got = g[:, wi]
        loss = (
            45 * (got[:, :3, 3] - w[:, :3, 3]).square().sum(1).mean()
            + 0.22 * (got[:, :3, :3] - w[:, :3, :3]).square().sum((1, 2)).mean()
        )
        loss += (
            0.012 * torch.diff(pp[:, :9], dim=0).square().mean()
            + 0.06 * torch.diff(pp[:, :9], n=2, dim=0).square().mean()
        )
        loss += (
            0.5
            * F_relu(
                -0.035
                - (
                    (g[:, a.ids[a.js[2]], :3, 3] - g[:, a.ids[a.js[1]], :3, 3])
                    @ (-tensor(fit["right"]))
                )
            )
            .square()
            .mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            q.copy_(project_params(torch.cat([q, f], 1))[:, :9])
    final = project_params(torch.cat([q.detach(), f], 1))
    full = tensor(smoothed(h, a, final.cpu().numpy()))
    _, g = a.vertices(q=full, coef=coef)
    pos = (g[:, wi, :3, 3] - w[:, :3, 3]).norm(dim=1)
    err = (g[:, wi, :3, :3].transpose(1, 2) @ w[:, :3, :3]).cpu().numpy()
    dR = Rotation.from_matrix(err).magnitude() * 180 / np.pi
    result = dict(seed)
    result["local"] = seed["local"].copy()
    result["local"][:, a.js, :3, :3] = a.rotations(full).cpu().numpy()
    return result, dict(
        position_max_mm=float(pos.max() * 1000),
        angle_max_deg=float(dR.max()),
        carry_angle_max_deg=float(dR[hold].max()),
        carry_position_max_mm=float(pos[hold].max() * 1000),
    )


def F_relu(x):
    return torch.relu(x)


def materialize(bank, id):
    h = Human()
    dr = HERE / KEY
    seed = dict(np.load(dr / "worker.npz"))
    z = dict(np.load(RUN / "a1-hoi-refinement/three-task/cup-feedback/probe.npz"))
    out = dr / f"actual-{bank}-{id:03d}"
    out.mkdir(exist_ok=True)
    r = next(x for x in read(dr / bank / "manifest.json") if x["i"] == id)
    H = np.array(r["H"])
    f = np.array(r["q"])
    W, F = curves(h, seed, z["T"], int(z["b"]), int(z["e"]), H, f, "wrap")
    result, info = realize(h, seed, W, F)
    write(out / "reach.json", info)
    np.savez_compressed(out / "worker.npz", **result)
    export_probe(z, h, result, None, out / "probe.npz")
    print(info, flush=True)


if __name__ == "__main__":
    materialize(sys.argv[1], int(sys.argv[2]))
