"""Share an isolated local wrist rotation between neighboring frames using the native angular bound."""

from common import *
from joints import logrot, exp


def project(k, seed, tag):
    dr = ROOT / "trials" / seed / k
    recipe = read(dr / "recipe.json")
    side = recipe["patch"]["side"]
    h = Rig(RUN)
    j = h.idx(side + "_Hand")
    d = dict(np.load(dr / "worker.npz"))
    R = d["local"][:, j, :3, :3].astype(float)
    time = np.load(REG / k / "views" / config(k)["default_view"] / "extrinsics.npz")[
        "timestamp_s"
    ]
    limit = np.radians(h.cap[j, 1] - 0.04) * np.diff(time) * 30
    for _ in range(20):
        delta = logrot(R[1:] @ R[:-1].transpose(0, 2, 1))
        angle = np.linalg.norm(delta, axis=1)
        bad = np.flatnonzero(angle > limit + 1e-7)
        if not len(bad):
            break
        for i in bad:
            vec = 0.5 * (1 - limit[i] / angle[i]) * delta[i]
            R[i] = exp(vec) @ R[i]
            R[i + 1] = exp(-vec) @ R[i + 1]
    d["local"][:, j, :3, :3] = R
    dst = ROOT / "trials" / tag / k
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / "worker.npz", **d)
    recipe.update(
        variant=tag,
        parent_trial=seed,
        parent_sha256=digest(dr / "worker.npz"),
        local_rate_deg_per_frame=float(h.cap[j, 1] - 0.04),
    )
    write(dst / "recipe.json", recipe)


if __name__ == "__main__":
    project(*sys.argv[1:])
