from common import *
from fingers import Finger
from joints import logrot, exp, measure
from replan import axis, euler, D
from contact import skin_points
from shoulder import humeral
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from scipy import sparse
from scipy.sparse.linalg import spsolve


def solve(k, variant="A"):
    root = ROOT / "trials" / variant / k
    root.mkdir(exist_ok=True, parents=True)
    cfg = config(k)
    profile = ROOT / "profiles" / k
    patch = read(profile / "patch.json")
    s = patch["side"]
    slots = patch["slots"]
    b, e = patch["window"]
    feature = patch["kind"]
    goals = np.array(patch["surface_targets"])
    model = np.load(profile / "model.npz")
    T = model["T"]
    inv = np.linalg.inv(T)
    sign = 1 if s == "R" else -1
    original_goal = goals.copy()
    if variant in ("D", "E", "F", "G") and feature != "push":
        from alternate import alternate

        patch = alternate(k, patch, model["tri"], variant)
        goals = np.array(patch["surface_targets"])
    if variant in ("F", "G") and k in (
        "close_the_microwave_part1",
        "open_the_microwave_right_arm_part1",
    ):
        b = 0 if k.startswith("close") else 76
        patch = dict(patch, window=[b, e])
    h = Rig(RUN)
    d = dict(np.load(REG / k / "worker.npz"))
    l = d["local"]
    g = h.fk(l, d["world_transform"])
    n = len(l)
    fr = np.arange(n)
    shoulder = [g[:, h.idx(i + "_Upperarm"), :3, 3] for i in "LR"]
    mid = (shoulder[0] + shoulder[1]) / 2
    out = shoulder[1] - shoulder[0]
    out[:, 2] = 0
    out = out / np.linalg.norm(out, axis=1, keepdims=True) * sign
    js = [h.idx(s + "_" + a) for a in ("Clavicle", "Upperarm", "Forearm", "Hand")]
    parent = g[:, h.parents[js[0]]]
    rest = h.rest[js, :3, :3]
    link = l[:, js][:, :, :3, 3].astype("d")
    rr = rest.transpose(0, 2, 1) @ l[:, js, :3, :3]
    q0 = np.c_[
        euler(rr[:, 0], "XZY")[:, :2],
        logrot(rr[:, 1]),
        euler(rr[:, 2], "XYZ")[:, :2],
        euler(rr[:, 3], "YXZ"),
    ]

    def ramp(x):
        x = np.clip(x, 0, 1)
        return x * x * (3 - 2 * x)

    blend = ramp((fr - b + 30) / 30) * ramp((e + 26 - fr) / 26)
    pre = ramp((fr - b + 43) / 18) * (1 - ramp((fr - b + 16) / 16))
    base = skin_points(RUN, s, g)[:, slots]
    tar = goals @ T[:, :3, :3].transpose(0, 2, 1) + T[:, None, :3, 3]
    goal = base * (1 - blend[:, None, None]) + tar * blend[:, None, None]
    goal += pre[:, None, None] * np.array([0, 0, 0.028 if feature == "rim" else 0.010])
    if variant != "A":
        normal = T[:, :3, 1]
        goal += pre[:, None, None] * (
            np.array([0, 0, 0.075]) if feature == "rim" else 0.085 * normal[:, None, :]
        )
    if k == "close_the_microwave_right_arm" and variant in ("F", "G"):
        away = ramp((b - fr) / max(1, b)) + ramp((fr - e) / 70)
        goal = tar + away[:, None, None] * (
            0.060 * T[:, None, :3, 1] + np.array([0, 0, 0.030])
        )
    mesh = np.load(RUN / "a1-joint-replan" / ("skin-" + s + ".npz"))
    fingers = [Finger(h, l, mesh, i, s, variant != "A") for i in range(5)]
    qprior = np.column_stack([f.q for f in fingers])
    armprior = np.repeat(q0[0:1], n, axis=0)
    q = np.c_[armprior, qprior]
    sizes = np.cumsum([10] + [f.q.shape[1] for f in fingers])
    starts = sizes[:-1]
    ends = sizes[1:]
    lo = np.concatenate(
        [
            np.array([-10, -24, -155, -155, -155, 3, -78, -40, -20, -38]) * D,
            *[f.lo for f in fingers],
        ]
    )
    hi = np.concatenate(
        [
            np.array([36, 24, 155, 155, 155, 142, 78, 40, 20, 38]) * D,
            *[f.hi for f in fingers],
        ]
    )
    dim = q.shape[1]
    eye = np.eye(dim)
    I = sparse.eye(n, format="csr")
    vel = I[1:] - I[:-1]
    acc = vel[1:] - vel[:-1]
    temporal = sparse.kron(
        2.8 * vel.T @ vel + 18 * acc.T @ acc, sparse.eye(dim), format="csr"
    )
    bone = h.rest[js[2], :3, 3].copy()
    bone /= np.linalg.norm(bone)
    palm_id = np.flatnonzero(mesh["dom"] == js[-1])
    wt = mesh["weight"][palm_id]
    cloud = mesh["offset"][palm_id, wt.argmax(1)]
    palm = cloud[np.unique(np.r_[cloud.argmin(0), cloud.argmax(0)])]
    # Conservatively enforce the door section near the actual operating site, allowing the hand around its upper and side edges.
    panel = np.load(profile / "panel.npz")
    W, t, H = patch["mesh_size"]
    ij = np.round(
        goals[:, [0, 2]]
        / np.array([W, H])
        * np.array(panel["low"].shape).__sub__([1, 1])
    ).astype(int)
    low = float(np.median(panel["low"][ij[:, 0], ij[:, 1]]))
    high = float(np.median(panel["high"][ij[:, 0], ij[:, 1]]))
    center = np.mean(goals, axis=0)
    if feature == "handle":
        cyl_lo, cyl_hi = (
            original_goal[:, 1].min() + 0.0008,
            original_goal[:, 1].max() - 0.0008,
        )
        cyl_xy = np.array([np.median(original_goal[:, 0]), (cyl_lo + cyl_hi) / 2])
        radius = (cyl_hi - cyl_lo) / 2
    motion_cam = "eyes" if "eyes" in cfg["views"] else cfg["default_view"]
    a = np.load(REG / k / "views" / motion_cam / "extrinsics.npz")
    cam = a["T_world_from_camera_cv"][:, :3, 3]
    wrist_old = g[:, js[-1]]
    neutral = wrist_old[0, :3, :3]

    def arm(q):
        mats = np.stack(
            [
                axis(0, q[:, 0]) @ axis(2, q[:, 1]),
                exp(q[:, 2:5]),
                axis(0, q[:, 5]) @ axis(1, q[:, 6]),
                axis(1, q[:, 7]) @ axis(0, q[:, 8]) @ axis(2, q[:, 9]),
            ],
            1,
        )
        r = parent[:, :3, :3]
        pos = parent[:, :3, 3]
        joints = []
        for j in range(4):
            pos = pos + (r @ link[:, j, :, None])[:, :, 0]
            r = r @ rest[j] @ mats[:, j]
            joints.append(pos)
        return mats, joints, r

    phase = blend[:, None]
    proj = lambda x: (x * out).sum(1)
    ray = goal.mean(1) - cam
    length = np.linalg.norm(ray, axis=1)
    ray /= np.maximum(length, 0.001)[:, None]

    def lookup(grid, x, z):
        # Bilinear lookup, in the physical panel section at the current sample.
        i = np.clip(x / W * (grid.shape[0] - 1), 0, grid.shape[0] - 1.0001)
        j = np.clip(z / H * (grid.shape[1] - 1), 0, grid.shape[1] - 1.0001)
        a = i.astype(int)
        b = j.astype(int)
        u = i - a
        v = j - b
        return (1 - u) * ((1 - v) * grid[a, b] + v * grid[a, b + 1]) + u * (
            (1 - v) * grid[a + 1, b] + v * grid[a + 1, b + 1]
        )

    lo_grid = panel["low"]
    hi_grid = panel["high"]

    def residual(q):
        mats, (_, S, E, P), r = arm(q)
        hands = [f.fk(q[:, i:j]) for f, i, j in zip(fingers, starts, ends)]
        tips = np.stack([hands[i][0] for i in slots], 1)
        world = P[:, None] + tips @ r.transpose(0, 2, 1)
        xyz = (
            np.concatenate(
                [np.tile(palm[None], (n, 1, 1))] + [f[2] for f in hands], axis=1
            )
            @ r.transpose(0, 2, 1)
            + P[:, None]
        )
        local = xyz @ inv[:, :3, :3].transpose(0, 2, 1) + inv[:, None, :3, 3]
        x, y, z = local.transpose(2, 0, 1)
        depth = np.minimum.reduce([x, W - x, z, H - z, y - low, high - y])
        if feature == "handle":
            depth = np.maximum(
                depth,
                np.minimum.reduce(
                    [
                        radius - np.linalg.norm(local[:, :, :2] - cyl_xy, axis=2),
                        z - H * 0.23,
                        H * 0.76 - z,
                    ]
                ),
            )
        if variant != "A":
            upper = lookup(hi_grid, x, z)
            lower = lookup(lo_grid, x, z)
            edges = np.minimum.reduce([x, W - x, z, H - z])
            if feature in ("push", "handle"):
                depth = np.minimum(edges, upper - y)
                if feature == "handle":
                    depth = np.maximum(
                        depth,
                        np.minimum.reduce(
                            [
                                radius
                                - np.linalg.norm(local[:, :, :2] - cyl_xy, axis=2),
                                z - H * 0.23,
                                H * 0.76 - z,
                            ]
                        ),
                    )
            else:
                depth = np.minimum.reduce([edges, upper - y, y - lower])
                # At the upper edge keep all knuckles above, with the thumb and opposing pads on separate faces.
                pos = len(palm)
                depth[:, :pos] = np.maximum(
                    depth[:, :pos],
                    np.minimum(edges[:, :pos], upper[:, :pos] - y[:, :pos]),
                )
                for j, (_, _, cloud) in enumerate(hands):
                    sl = slice(pos, pos + cloud.shape[1])
                    pos += cloud.shape[1]
                    plane = (
                        (upper[:, sl] - y[:, sl])
                        if j == 0
                        else (y[:, sl] - lower[:, sl])
                    )
                    if variant not in ("D", "E", "F", "G"):
                        depth[:, sl] = np.maximum(
                            depth[:, sl], np.minimum(edges[:, sl], plane) * phase
                        )
        pressure = np.maximum(depth + (0.0004 if variant != "A" else -0.001), 0)
        pl = P[:, None] @ inv[:, :3, :3].transpose(0, 2, 1) + inv[:, None, :3, 3]
        pl = pl[:, 0]
        sh = Rotation.from_matrix(mats[:, 1]).as_quat()
        tw = abs(
            (2 * np.arctan2(sh[:, :3] @ bone, sh[:, 3]) + np.pi) % (2 * np.pi) - np.pi
        )
        line = []
        for U, V, rad in [(S, E, 0.10), (E, P, 0.060)]:
            for u in (0.20, 0.47, 0.74):
                X = U * (1 - u) + V * u - cam
                tproj = np.minimum(
                    np.maximum(0, (X * ray).sum(1)), np.maximum(0.015, length - 0.045)
                )
                line.append(
                    np.maximum(
                        rad - np.linalg.norm(X - ray * tproj[:, None], axis=1), 0
                    )
                )
        lift = (
            np.maximum(H + 0.056 - pl[:, 2], 0)
            if feature == "rim"
            else np.maximum(high + 0.036 - pl[:, 1], 0)
        )
        return np.c_[
            ((world - goal) * 11).reshape(n, -1),
            pressure * (5.0 if variant != "A" else 2.8),
            pressure.max(1) * (15.0 if variant != "A" else 7.0),
            blend
            * lift
            * (4.0 if feature == "rim" and variant in ("D", "E", "F", "G") else 1.5),
            (r - neutral).reshape(n, 9) * 0.048,
            (q[:, :10] - armprior) * 0.020,
            (q[:, 10:] - qprior) * 0.010,
            np.maximum(0.16 - proj(E - mid), 0) * 4,
            np.maximum(E[:, 2] - S[:, 2] + 0.075, 0) * 2.5,
            np.stack(line, 1) * 2.8,
            np.maximum(tw - 62 * D, 0) * 1.2,
            np.maximum(np.linalg.norm(q[:, 2:5], axis=1) - 148 * D, 0),
            np.maximum(np.linalg.norm(q[:, :2], axis=1) - 42.6 * D, 0),
        ]

    # Independently initialize each trial, with a gentle time coupling across approach, contact and release.
    for it in range(65):
        v = residual(q)
        jac = np.stack([(residual(q + di * 0.000045) - v) / 0.000045 for di in eye], 2)
        jt = jac.transpose(0, 2, 1)
        grad = (jt @ v[:, :, None])[:, :, 0] + (temporal @ q.ravel()).reshape(n, dim)
        A = (
            sparse.bsr_matrix(
                (jt @ jac + eye * 0.002, np.arange(n), np.arange(n + 1)),
                shape=(n * dim, n * dim),
            ).tocsr()
            + temporal
        )
        block = ((q < lo + 0.00004) & (grad > 0)) | ((q > hi - 0.00004) & (grad < 0))
        mask = sparse.diags((~block).ravel().astype(float))
        dq = spsolve(
            (mask @ A @ mask + sparse.diags(block.ravel().astype(float))).tocsc(),
            (-grad * ~block).ravel(),
        ).reshape(n, dim)
        q = (q + 0.8 * dq / np.maximum(1, abs(dq).max(1) / 0.15)[:, None]).clip(lo, hi)
    q = gaussian_filter1d(q, 1.35, axis=0, mode="nearest")
    l[:, js, :3, :3] = rest @ arm(q)[0]
    for f, i, j in zip(fingers, starts, ends):
        l[:, f.js, :3, :3] = f.rest @ f.fk(q[:, i:j])[1]
    np.savez_compressed(root / "worker.npz", **d)
    write(
        root / "recipe.json",
        dict(
            seed_sha256=digest(REG / k / "worker.npz"),
            patch=patch,
            variant=variant,
            method="time-coupled bounded arm and five-finger IK with mesh contact and elbow clearance",
        ),
    )


if __name__ == "__main__":
    solve(*sys.argv[1:])
