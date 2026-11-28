"""Positive and negative controls for the independent free-object test."""

from dynamic_passive import *
from itertools import product


def block(w, h, d):
    return np.array(list(product([-w, w], [-h, h], [-d, d])))


def control():
    n = 180
    b = 45
    e = 140
    t = np.arange(n)
    T = np.repeat(np.eye(4)[None], n, axis=0)
    u = np.clip((t - 60) / 70, 0, 1)
    T[:, 2, 3] = 0.03 + 0.18 * u * u * (3 - 2 * u)
    z = dict(T=T, table=0.0, b=b, e=e, mass=0.10, obj_0=block(0.028, 0.024, 0.03))
    close = np.clip((t - 10) / 30, 0, 1)
    for i in (-1, 1):
        name = str(i)
        p = T[:, :3, 3].copy()
        p[:, 0] = i * (0.028 + 0.008 - 0.002 + 0.04 * (1 - close))
        z["after_g_" + name] = block(0.008, 0.02, 0.016)
        z["after_pos_" + name] = p
        z["after_rot_" + name] = T[:, :3, :3]
    for variant in ("after", "no_hand"):
        out = simulate(z, variant=variant)
        print(variant, out, flush=True)
        assert out["passed"] == (variant == "after")


if __name__ == "__main__":
    control()
