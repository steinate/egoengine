"""Perturb only the wrist's object-relative pose and replay each trial with the object unactuated."""

from dynamic_passive import *
from scipy.stats import qmc
from functools import partial


def ease(t):
    t = np.clip(t, 0, 1)
    return t**3 * (10 - 15 * t + 6 * t * t)


def transform(T, b, e, origin, delta):
    k = np.arange(len(T))
    weight = ease((k - (b - 55)) / 40) * (1 - ease((k - e) / 40))
    L = Rotation.from_rotvec(weight[:, None] * np.deg2rad(delta[3:])).as_matrix()
    W = T[:, :3, :3]
    rot = W @ L @ W.transpose(0, 2, 1)
    focus = T[:, :3, 3] + W @ origin
    shift = (W @ (weight[:, None] * delta[:3] / 1000)[..., None])[..., 0]
    p = focus + shift - (rot @ focus[..., None])[..., 0]
    return rot, p


def change(z, origin, delta):
    out = dict(z)
    R, p = transform(z["T"], int(z["b"]), int(z["e"]), origin, delta)
    for k in z:
        if k.startswith("after_pos_"):
            out[k] = (R @ z[k][..., None])[..., 0] + p
        elif k.startswith("after_rot_"):
            out[k] = R @ z[k]
    return out


def trial(arg):
    dr, i, delta = arg
    z = dict(np.load(dr / "021.npz"))
    H = next(x for x in json.loads((dr / "manifest.json").read_text()) if x["i"] == 21)[
        "H"
    ]
    z = change(z, np.array(H)[:3, 3], delta)
    return dict(i=i, delta=delta.tolist(), **simulate(z))


if __name__ == "__main__":
    dr = Path(sys.argv[1])
    out = []
    offsets = (qmc.Sobol(6, scramble=True, seed=28).random_base2(7) - 0.5) * [
        12,
        12,
        12,
        20,
        20,
        20,
    ]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for row in pool.map(trial, [(dr, i, d) for i, d in enumerate(offsets)]):
            out.append(row)
            if row["passed"]:
                print("pass", row, flush=True)
            if len(out) % 16 == 0:
                (dr / "offsets.json").write_text(json.dumps(out))
