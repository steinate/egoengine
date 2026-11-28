"""Select a smooth sub-centimetre shift on one handle as a calibrated camera approaches its edge."""

from common import *
from joints import exp, logrot
from inspect_hand import inspect
from handle_shell import check
from scipy.ndimage import gaussian_filter1d


def fit(k, seed, other, tag):
    a = ROOT / "trials" / seed / k
    b = ROOT / "trials" / other / k
    rec = read(b / "recipe.json")
    p = rec["patch"]
    start, end = p["window"]
    data = dict(np.load(a / "worker.npz"))
    r0 = data["local"][:, :, :3, :3].copy()
    alt = np.load(b / "worker.npz")["local"][:, :, :3, :3]
    ids = np.flatnonzero((r0 != alt).any(axis=(0, 2, 3)))
    rel = logrot(alt[:, ids] @ r0[:, ids].swapaxes(-2, -1))
    n = len(r0)
    levels = np.linspace(0, 1.25, 11)
    cost = []
    for i, level in enumerate(levels):
        testtag = tag + "-sample" + str(i)
        d = ROOT / "trials" / testtag / k
        d.mkdir(parents=True, exist_ok=True)
        data["local"][:, ids, :3, :3] = exp(rel * level) @ r0[:, ids]
        np.savez_compressed(d / "worker.npz", **data)
        write(d / "recipe.json", rec)
        inspect(k, testtag)
        check(k, testtag)
        info = ROOT / "audit" / k
        g = np.load(info / (testtag + "-geometry.npz"))
        peak = 1000 * np.maximum(
            g["skin_depth_m"],
            np.load(info / (testtag + "-handle-shell.npz"))["depth_m"],
        )
        w = (
            20 * np.maximum(0, peak - 2.76) ** 2
            + 0.03 * np.maximum(0, peak - 1.8) ** 2
            + 0.015 * level**2
        )
        for key, mult in [
            ("held_contacts", 160),
            ("framed_eyes", 55),
            ("framed_aligned", 25),
        ]:
            v = g[key]
            touch = v[:, 0] & v[:, 1:].any(1)
            w[start:end] += mult * (~touch)
        cost.append(w)
    cost = np.stack(cost, 1)
    dist = abs(levels[:, None] - levels[None])
    smooth = 8 * dist**2 + 1e6 * (dist > 0.25)
    back = []
    dp = cost[0]
    for i in range(1, n):
        v = dp[:, None] + smooth
        prev = v.argmin(0)
        back.append(prev)
        dp = v[prev, np.arange(len(levels))] + cost[i]
    j = dp.argmin()
    path = [j]
    for prev in back[::-1]:
        j = prev[j]
        path.append(j)
    weight = gaussian_filter1d(levels[path[::-1]], 1.1, mode="nearest")
    data["local"][:, ids, :3, :3] = exp(rel * weight[:, None, None]) @ r0[:, ids]
    out = ROOT / "trials" / tag / k
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "worker.npz", **data)
    rec.update(
        variant=tag,
        parent_trial=seed,
        parent_sha256=digest(a / "worker.npz"),
        second_trial=other,
        second_sha256=digest(b / "worker.npz"),
        grip_weight=weight.tolist(),
    )
    write(out / "recipe.json", rec)
    inspect(k, tag)
    check(k, tag)


if __name__ == "__main__":
    fit(*sys.argv[1:])
