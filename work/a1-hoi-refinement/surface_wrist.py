import numpy as np


def unit(x):
    return x / max(1e-10, np.linalg.norm(x))


def frame(v, n):
    u = unit(v)
    y = unit(np.cross(n, u))
    return np.stack([u, y, np.cross(u, y)], axis=1)


def translate_wrist(h, side, loc, world, delta):
    h.world = world
    out = loc.copy()
    js = [h.idx(side + "_" + s) for s in ("Upperarm", "Forearm", "Hand")]
    for l, dt in zip(out, delta):
        if np.linalg.norm(dt) < 0.0001:
            continue
        g = h.fk(l)
        a, b, c = g[js, :3, 3]
        d = c + dt - a
        u = unit(d)
        l1 = np.linalg.norm(b - a)
        l2 = np.linalg.norm(c - b)
        length = np.clip(np.linalg.norm(d), abs(l1 - l2) + 1e-5, l1 + l2 - 1e-5)
        r = (l1 * l1 - l2 * l2 + length * length) / (2 * length)
        elbow = (
            a
            + r * u
            + np.sqrt(max(0.0, l1 * l1 - r * r)) * unit(b - a - u * ((b - a) @ u))
        )
        w = a + length * u
        n = np.cross(b - a, c - b)
        m = np.cross(elbow - a, w - elbow)
        targets = [
            frame(elbow - a, m) @ frame(b - a, n).T @ g[js[0], :3, :3],
            frame(w - elbow, m) @ frame(c - b, n).T @ g[js[1], :3, :3],
            g[js[2], :3, :3],
        ]
        for j, R in zip(js, targets):
            l[j, :3, :3] = h.fk(l)[h.parents[j], :3, :3].T @ R
    return out
