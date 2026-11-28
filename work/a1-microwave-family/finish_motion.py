"""Distribute approach rotations over the available time and bound isolated moving-frame wrist spikes."""

from common import *
from joints import geo, logrot, exp
from scipy.ndimage import gaussian_filter1d


def finish(k, seed, variant="K", strength="1"):
    dr = ROOT / "trials" / seed / k
    cfg = read(dr / "recipe.json")
    p = cfg["patch"]
    b, e = p["window"]
    s = p["side"]
    h = Rig(RUN)
    d = dict(np.load(dr / "worker.npz"))
    l = d["local"]
    names = (
        "Clavicle",
        "Upperarm",
        "Forearm",
        "Hand",
        "Thumb",
        "Index",
        "Mid",
        "Ring",
        "Pinky",
    )
    ids = [
        i
        for i, name in enumerate(h.names)
        if name.startswith(s + "_")
        and any(
            name[2:] == t
            or name[2:].removesuffix("1").removesuffix("2").removesuffix("3") == t
            for t in names
        )
    ]
    j = h.idx(s + "_Hand")
    n = len(l)
    fr = np.arange(n)
    R = l[:, ids, :3, :3].copy()
    if b > 10 and variant != "S":
        w = h.fk(l, d["world_transform"])[:, j]
        step = geo(w[1 : b + 1, :3, :3] @ w[:b, :3, :3].transpose(0, 2, 1))
        dist = np.linalg.norm(np.diff(w[: b + 1, :3, 3], axis=0), axis=1) * 160
        arc = np.r_[0, np.cumsum(np.sqrt(step**2 + dist**2) + 0.25)]
        sample = np.interp(np.linspace(0, arc[-1], b + 1), arc, np.arange(b + 1))
        lo = sample.astype(int)
        hi = np.minimum(lo + 1, b)
        time = sample - lo
        l[: b + 1, ids, :3, :3] = (
            exp(logrot(R[hi] @ R[lo].swapaxes(-1, -2)) * time[:, None, None]) @ R[lo]
        )
    if k == "open_the_microwave_right_arm_part1":
        # Keep the original hinge samples; ease only local bone coordinates around the fast hinge step.
        weight = np.exp(-0.5 * ((fr - 145.5) / 4.0) ** 2) * float(strength)
        for jj in ids:
            q = logrot(h.rest[jj, :3, :3].T @ l[:, jj, :3, :3])
            smooth = gaussian_filter1d(q, 1.8, axis=0, mode="nearest")
            l[:, jj, :3, :3] = h.rest[jj, :3, :3] @ exp(
                q + (smooth - q) * weight[:, None]
            )
    dst = ROOT / "trials" / variant / k
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / "worker.npz", **d)
    cfg.update(
        variant=variant,
        parent_trial=seed,
        parent_sha256=digest(dr / "worker.npz"),
        approach="uniform wrist path length including rotation",
        smoothing_strength=float(strength),
    )
    write(dst / "recipe.json", cfg)


if __name__ == "__main__":
    finish(*sys.argv[1:])
