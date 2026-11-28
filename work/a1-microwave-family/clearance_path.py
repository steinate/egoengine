"""Fit a short smooth wrist detour around colliding mesh vertices without changing grasp timing."""

from common import *
from field import Panel
from contact import skin_points
from joints import exp, logrot
from replan import axis, euler, D
from scipy.ndimage import gaussian_filter1d
from itertools import product


def adjust(k, src, tag, scale="1"):
    seed = ROOT / "trials" / src / k
    recipe = read(seed / "recipe.json")
    patch = recipe["patch"]
    side = patch["side"]
    profile = ROOT / "profiles" / k
    panel = Panel(profile)
    T = np.load(profile / "model.npz")["T"]
    inv = np.linalg.inv(T)
    h = Rig(RUN)
    data = dict(np.load(seed / "worker.npz"))
    l = data["local"]
    g = h.fk(l, data["world_transform"])
    b, e = patch["window"]
    original = np.array(read(profile / "patch.json")["surface_targets"])
    radius = np.ptp(original[:, 1]) / 2 - 0.0008
    center = [
        np.median(original[:, 0]),
        (max(original[:, 1]) + min(original[:, 1])) / 2,
    ]
    H = patch["mesh_size"][2]

    shellfit = tag.startswith("grip")
    if shellfit:
        from scipy.ndimage import map_coordinates

        zgrid = np.load(profile / "handle-shell.npz")
        grid = zgrid["depth"]
        org = zgrid["origin"]
        step_m = zgrid["step"]
        slots = patch["slots"]
        target = np.array(patch["surface_targets"])
        dom = np.load(RUN / "a1-joint-replan" / ("skin-" + side + ".npz"))["dom"]
        fingers = [
            np.flatnonzero(
                dom
                == h.idx(
                    side + "_" + ["Thumb", "Index", "Mid", "Ring", "Pinky"][s] + "3"
                )
            )
            for s in slots
        ]

    def depth(p):
        z = panel.depth(p)
        if patch["kind"] == "handle":
            rod = np.minimum(
                np.minimum(
                    radius - np.linalg.norm(p[..., :2] - center, axis=-1),
                    p[..., 2] - 0.23 * H,
                ),
                0.76 * H - p[..., 2],
            )
            z = np.maximum(z, rod)
        if shellfit:
            vox = ((p - org) / step_m).reshape(-1, 3).T
            exact = map_coordinates(grid, vox, order=1, mode="constant").reshape(
                p.shape[:-1]
            )
            z = np.maximum(z, exact)
        return z

    depths = np.load(ROOT / "audit" / k / (src + "-geometry.npz"))["skin_depth_m"]
    if shellfit:
        depths = np.maximum(
            depths, np.load(ROOT / "audit" / k / (src + "-handle-shell.npz"))["depth_m"]
        )
    bad = np.flatnonzero(depths > 0.00195)
    n = len(l)
    shift = np.zeros((n, 3))
    directions = np.array([a for a in product([-1, 0, 1], repeat=3) if any(a)])
    directions = directions / np.linalg.norm(directions, axis=1)[:, None]
    for i in bad:
        w = skin_points(RUN, side, g[i : i + 1], slice(None))[0]
        points = w @ inv[i, :3, :3].T + inv[i, :3, 3]
        origin = depth(points)
        maximum = 0.028 if i < b or i >= e else 0.006
        selected = points[origin > -0.001 - maximum]
        if not len(selected):
            continue

        def contact_cost(offers):
            if not shellfit or i < b or i >= e:
                return 0
            errors = []
            for j, indices in enumerate(fingers):
                sign = 1 if j == 0 else -1
                diff = points[indices][None] + offers[:, None] - target[j]
                face = sign * diff[:, :, 1] + 0.0008
                loss = np.maximum.reduce(
                    [
                        np.maximum(-0.0015 - face, 0),
                        np.maximum(face - 0.0035, 0),
                        np.maximum(abs(diff[:, :, 0]) - 0.0047, 0),
                        np.maximum(
                            np.linalg.norm(diff[:, :, [0, 2]], axis=2) - 0.015, 0
                        ),
                    ]
                )
                errors.append(loss.min(1))
            return (errors[0] + np.minimum(errors[1], errors[2])) * 8

        best = np.zeros(3)
        score0 = max(0, origin.max() - 0.00155) * 5 + contact_cost(best[None])
        for step in [0.004, 0.002, 0.001, 0.0005, 0.00025]:
            for _ in range(9):
                offers = best + directions * step
                offers = offers[np.linalg.norm(offers, axis=1) <= maximum]
                vv = depth(selected[None] + offers[:, None])
                cost = (
                    np.maximum(0, vv.max(axis=1) - 0.00155) * 5
                    + np.linalg.norm(offers, axis=1) * 0.24
                    + contact_cost(offers)
                )
                index = cost.argmin()
                if cost[index] >= score0 - 1e-6:
                    break
                best = offers[index]
                score0 = cost[index]
        shift[i] = best
    # Fill only tiny gaps between neighboring corrections. Smooth start/end of each local detour.
    amount = np.linalg.norm(shift, axis=1)
    sm = gaussian_filter1d(shift, 1.35, axis=0, mode="nearest")
    blur = gaussian_filter1d(amount, 1.35, mode="nearest")
    shift = (
        0.45 * shift
        + 0.55 * sm * (np.maximum(blur, amount) / np.maximum(blur, 1.0e-9))[:, None]
    ) * float(scale)
    translate(h, l, g, side, T, shift)
    dst = ROOT / "trials" / tag / k
    dst.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dst / "worker.npz", **data)
    recipe.update(
        variant=tag,
        parent_trial=src,
        parent_sha256=digest(seed / "worker.npz"),
        method="Surface-aware wrist clearance path with bounded native arm IK",
        clearance_scale=float(scale),
        door_frame_displacement=shift.tolist(),
    )
    write(dst / "recipe.json", recipe)


def translate(h, l, g, side, T, shift):
    n = len(l)
    arm = [h.idx(side + "_" + x) for x in ("Clavicle", "Upperarm", "Forearm", "Hand")]
    rest = h.rest[arm, :3, :3]
    link = l[:, arm][:, :, :3, 3]
    parent = g[:, h.parents[arm[0]]]
    rr = rest.transpose(0, 2, 1) @ l[:, arm, :3, :3]
    q = np.c_[
        euler(rr[:, 0], "XZY")[:, :2],
        logrot(rr[:, 1]),
        euler(rr[:, 2], "XYZ")[:, :2],
        euler(rr[:, 3], "YXZ"),
    ]
    start = q.copy()
    lo = np.array([-10, -24, -155, -155, -155, 3, -79, -42, -20, -39]) * D
    hi = np.array([36, 24, 155, 155, 155, 142, 79, 42, 20, 39]) * D

    def fk(q):
        m = np.stack(
            [
                axis(0, q[:, 0]) @ axis(2, q[:, 1]),
                exp(q[:, 2:5]),
                axis(0, q[:, 5]) @ axis(1, q[:, 6]),
                axis(1, q[:, 7]) @ axis(0, q[:, 8]) @ axis(2, q[:, 9]),
            ],
            1,
        )
        p = parent[:, :3, 3]
        R = parent[:, :3, :3]
        for j in range(4):
            p = p + (R @ link[:, j, :, None])[:, :, 0]
            R = R @ rest[j] @ m[:, j]
        return m, p, R

    m, p, R = fk(q)
    target = p + (T[:, :3, :3] @ shift[:, :, None])[:, :, 0]
    eye = np.eye(10)

    def residual(q):
        _, p1, R1 = fk(q)
        return np.c_[(p1 - target) * 10, (R1 - R).reshape(n, 9), 0.006 * (q - start)]

    for _ in range(28):
        r = residual(q)
        J = np.stack([(residual(q + di * 0.00003) - r) / 0.00003 for di in eye], 2)
        jt = J.transpose(0, 2, 1)
        delta = np.linalg.solve(jt @ J + 0.0004 * eye, -jt @ r[:, :, None])[:, :, 0]
        q = np.clip(q + delta, lo, hi)
    ids = np.flatnonzero(np.linalg.norm(shift, axis=1) > 1e-8)
    l[ids[:, None], arm, :3, :3] = rest @ fk(q)[0][ids]


if __name__ == "__main__":
    adjust(*sys.argv[1:])
