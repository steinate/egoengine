"""Search anatomically bounded finger closure on a realized Worker arm, including before lift-off."""

from cup_search import *
from scipy.stats import qmc


def variants():
    dr = HERE / KEY
    out = dr / "pressure"
    out.mkdir(exist_ok=True)
    base = dr / "actual-wrap-021"
    z = dict(np.load(base / "probe.npz"))
    d = dict(np.load(base / "worker.npz"))
    h = Human()
    a = ArmSkin(h, "L", d["local"], d["world_transform"], False)
    q = a.params().cpu().numpy()
    b, e = int(z["b"]), int(z["e"])
    t = np.arange(len(q))
    rise = z["T"][:, 2, 3] - z["T"][b, 2, 3]
    load = ease((t - b + 20) / 20) * ease((e + 12 - t) / 12)
    moving = ease(np.maximum(rise, 0) / 0.05)
    dims = (qmc.Sobol(6, scramble=True, seed=43).random_base2(6) - 0.5) * [
        0.46,
        0.50,
        0.50,
        0.58,
        0.55,
        0.32,
    ]
    manifest = []
    for i, (a1, a2, a3, a4, a5, a6) in enumerate(dims):
        adj = np.zeros_like(q)
        adj[:, 9] = a1
        adj[:, 10] = a2
        adj[:, 11] = a3
        for j in range(14, 26, 3):
            adj[:, j + 1] = a4
            adj[:, j + 2] = a5
        adj[:, 12] = a6
        adj[:, 13] = a6 * 0.5
        qp = project_params(
            tensor(q + adj * load[:, None] * (0.8 + 0.2 * moving[:, None]))
        )
        s = dict(d)
        s["local"] = d["local"].copy()
        s["local"][:, a.js[4:], :3, :3] = a.rotations(qp)[:, 4:].cpu().numpy()
        export_probe(z, h, s, None, out / f"{i:03d}.npz")
        manifest.append(dict(i=i, change=dims[i].tolist()))
    write(out / "manifest.json", manifest)


if __name__ == "__main__":
    variants()
