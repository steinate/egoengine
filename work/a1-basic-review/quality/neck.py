"""Redistribute static neck flexion while preserving the original eye centre and arm FK."""

from quality import *
from scipy.optimize import minimize
import os


def fix(h, k):
    dr = HERE / k
    d = dict(np.load(dr / "worker.npz"))
    local = d["local"][0].astype(float)
    h.world = d["world_transform"]
    js = [h.idx(s) for s in ["NeckTwist01", "NeckTwist02", "Head"]]
    eyes = [h.idx(s + "_Eye") for s in "LR"]
    before = h.fk(local)
    q0 = Rotation.from_matrix(
        h.rest[js, :3, :3].transpose(0, 2, 1) @ local[js, :3, :3]
    ).as_rotvec()
    caps = np.deg2rad([39.95, 39.95, 44.95])
    goal = before[eyes, :3, 3].mean(0)
    if not np.any(np.linalg.norm(q0, axis=1) > caps):
        return

    def kin(x):
        p = local.astype(float, copy=True)
        p[js, :3, :3] = (
            h.rest[js, :3, :3] @ Rotation.from_rotvec(x.reshape(-1, 3)).as_matrix()
        )
        return p, h.fk(p)

    def loss(x):
        p, g = kin(x)
        return (
            np.sum((g[eyes, :3, 3] - before[eyes, :3, 3]) ** 2) * 3e5
            + np.sum((g[js[-1], :3, :3] - before[js[-1], :3, :3]) ** 2) * 0.3
            + 0.0001 * np.sum((x - q0.ravel()) ** 2)
        )

    opt = minimize(
        loss,
        q0.ravel(),
        method="SLSQP",
        constraints=[
            {"type": "ineq", "fun": lambda x: caps**2 - (x.reshape(-1, 3) ** 2).sum(1)}
        ],
        options={"maxiter": 250, "ftol": 1e-12},
    )
    p, g = kin(opt.x)
    dist = np.linalg.norm(g[eyes, :3, 3].mean(0) - goal)
    if dist > 0.002 or np.any(
        np.linalg.norm(opt.x.reshape(-1, 3), axis=1) > caps + 0.0002
    ):
        raise RuntimeError((k, dist, opt.message))
    for side in "LR":
        assert np.allclose(g[h.idx(side + "_Hand")], before[h.idx(side + "_Hand")])
    d["local"][:, js, :3, :3] = p[js, :3, :3]
    backup = dr / "pre-neck.npz"
    if not backup.exists():
        os.link(dr / "worker.npz", backup)
    tmp = dr / "neck.npz"
    np.savez_compressed(tmp, **d)
    tmp.replace(dr / "worker.npz")
    write(
        dr / "neck.json",
        dict(
            max_eye_change_mm=float(dist * 1000),
            angles_deg=np.rad2deg(
                np.linalg.norm(opt.x.reshape(-1, 3), axis=1)
            ).tolist(),
        ),
    )


if __name__ == "__main__":
    h = Human()
    for row in read(LAYOUT / "tasks.json"):
        k = row["key"]
        try:
            fix(h, k)
            audit(h, k, True)
        except Exception:
            import traceback

            traceback.print_exc()
