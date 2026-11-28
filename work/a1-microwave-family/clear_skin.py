"""Active-set correction using native skinned vertices, fixed surface contacts and temporally coupled joint bounds."""

from common import *
from fingers import Finger
from joints import exp, logrot
from replan import axis, euler, D
from contact import skin_points
from field import Panel
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial.transform import Rotation


def clear(k, seed, variant="C"):
    dr = ROOT / "profiles" / k
    model = np.load(dr / "model.npz")
    T = model["T"]
    inv = np.linalg.inv(T)
    panel = Panel(dr)
    recipe = read(ROOT / "trials" / seed / k / "recipe.json")
    patch = recipe["patch"]
    side = patch["side"]
    slots = patch["slots"]
    b, e = patch["window"]
    kind = patch["kind"]
    exact = variant.startswith("shell")
    if exact:
        model_shell = np.load(dr / "handle-shell.npz")
        grid = model_shell["depth"]
        origin = model_shell["origin"]
        voxel = model_shell["step"]
        gradients = np.gradient(grid, voxel)
    goal = np.array(patch["surface_targets"])
    W, t, H = patch["mesh_size"]
    h = Rig(RUN)
    d = dict(np.load(ROOT / "trials" / seed / k / "worker.npz"))
    pose = d["local"]
    g = h.fk(pose, d["world_transform"])
    n = len(g)
    fr = np.arange(n)
    ix = np.arange(n)
    bl = np.clip((fr - b + 14) / 14, 0, 1) * np.clip((e + 14 - fr) / 14, 0, 1)
    arm = [h.idx(side + "_" + s) for s in ("Clavicle", "Upperarm", "Forearm", "Hand")]
    me = np.load(RUN / "a1-joint-replan" / ("skin-" + side + ".npz"))
    meshids = me["ids"]
    wt = me["weight"]
    offsets = me["offset"]
    dom = me["dom"]
    fingers = [Finger(h, pose, me, s, side) for s in range(5)]
    ids = arm + [j for f in fingers for j in f.js]
    rest = h.rest[ids, :3, :3]
    mapping = {j: i for i, j in enumerate(ids)}
    parents = [mapping.get(h.parents[j], -1) for j in ids]
    r0 = rest[:4].transpose(0, 2, 1) @ pose[:, arm, :3, :3]
    q = np.column_stack(
        [
            euler(r0[:, 0], "XZY")[:, :2],
            logrot(r0[:, 1]),
            euler(r0[:, 2], "XYZ")[:, :2],
            euler(r0[:, 3], "YXZ"),
        ]
        + [f.q for f in fingers]
    )
    start = q.copy()
    sizes = np.cumsum([10] + [f.q.shape[1] for f in fingers])
    dim = q.shape[1]
    eye = np.eye(dim)
    link = pose[:, ids][:, :, :3, 3]
    parent = g[:, h.parents[arm[0]]]
    lo = np.concatenate(
        [np.array([-10, -24, -155, -155, -155, 3, -79, -42, -20, -39]) * D]
        + [f.lo for f in fingers]
    )
    hi = np.concatenate(
        [np.array([36, 24, 155, 155, 155, 142, 79, 42, 20, 39]) * D]
        + [f.hi for f in fingers]
    )
    allids = [j for j in ids if j in dom]
    groups = [np.flatnonzero(dom == j) for j in allids]
    digit_j = np.array([mapping[f.js[-1]] for f in fingers])
    pad_offset = np.stack([f.tip for f in fingers])
    if kind == "handle":
        original = np.array(read(dr / "patch.json")["surface_targets"])
        cy = (original[:, 1].min() + original[:, 1].max()) / 2
        cx = np.median(original[:, 0])
        radius = np.ptp(original[:, 1]) / 2 - 0.0008

    def fk(q):
        mats = [
            axis(0, q[:, 0]) @ axis(2, q[:, 1]),
            exp(q[:, 2:5]),
            axis(0, q[:, 5]) @ axis(1, q[:, 6]),
            axis(1, q[:, 7]) @ axis(0, q[:, 8]) @ axis(2, q[:, 9]),
        ]
        for f, i, j in zip(fingers, sizes[:-1], sizes[1:]):
            v = q[:, i:j]
            r = axis(0, v[:, 0])
            if f.thumb:
                r = r @ axis(1, v[:, 1])
            mats.extend([r @ axis(2, v[:, -3]), axis(2, v[:, -2]), axis(2, v[:, -1])])
        mats = np.stack(mats, 1)
        rot = np.empty_like(mats)
        pos = np.empty((n, len(ids), 3))
        for j, pj in enumerate(parents):
            r, p = (
                (parent[:, :3, :3], parent[:, :3, 3])
                if pj < 0
                else (rot[:, pj], pos[:, pj])
            )
            pos[:, j] = p + (r @ link[:, j, :, None])[:, :, 0]
            rot[:, j] = r @ rest[j] @ mats[:, j]
        return mats, rot, pos

    I = sparse.eye(n, format="csr")
    vel = I[1:] - I[:-1]
    acc = vel[1:] - vel[:-1]
    temporal = sparse.kron(
        3.1 * vel.T @ vel + 17 * acc.T @ acc, sparse.eye(dim), format="csr"
    )

    def get_witness(mats, rot, pos):
        pose[:, ids, :3, :3] = rest @ mats
        gg = h.fk(pose, d["world_transform"])
        localskin = []
        for rr in np.array_split(fr, max(1, n // 14)):
            skin = skin_points(RUN, side, gg[rr], slice(None))
            localskin.append(
                skin @ inv[rr, :3, :3].transpose(0, 2, 1) + inv[rr, None, :3, 3]
            )
        pts = np.concatenate(localskin)
        x, y, z = pts.transpose(2, 0, 1)
        uv = np.stack(
            [x / W * (panel.low.shape[0] - 1), z / H * (panel.low.shape[1] - 1)]
        )
        low, high = [
            map_coordinates(grid, uv, order=1, mode="nearest")
            for grid in (panel.low, panel.high)
        ]
        edges = np.stack([x, W - x, z, H - z], 2)
        normals = np.array(
            [[-1, 0, 0], [1, 0, 0], [0, 0, -1], [0, 0, 1], [0, -1, 0], [0, 1, 0]], float
        )
        depths = np.concatenate(
            [edges, (y - low)[:, :, None], (high - y)[:, :, None]], 2
        )
        direction = depths.argmin(2)
        dep = depths.min(2)
        if kind in ("push", "handle"):
            # A pushing hand approaches the front; it must not tunnel from behind a thin panel.
            active = (y > low - 0.013) & (y < high + 0.0025)
            prefer = np.minimum(edges.min(2), high - y)
            dd = np.where(edges.min(2) < high - y, edges.argmin(2), 5)
            dep = np.where(active, prefer, dep)
            direction = np.where(active, dd, direction)
        unit = normals[direction]
        if kind == "handle":
            delta = pts[:, :, :2] - [cx, cy]
            lenxy = np.linalg.norm(delta, axis=2)
            rdepth = np.minimum.reduce([radius - lenxy, z - H * 0.23, H * 0.76 - z])
            mask = rdepth > dep
            nd = np.dstack(
                [delta / np.maximum(lenxy[:, :, None], 0.00001), np.zeros_like(x)]
            )
            unit = np.where(mask[:, :, None], nd, unit)
            dep = np.maximum(dep, rdepth)
        if kind == "rim" and variant != "C":
            # A finger spanning the two faces must pass OVER the upper rim. Pushing each
            # half to its independently nearest face leaves an entire phalanx threaded through the door.
            within = (
                (x > -0.002)
                & (x < W + 0.002)
                & (y > low - 0.0015)
                & (y < high + 0.0015)
                & (z > H - 0.11)
                & (z < H + 0.002)
            )
            need = H - z + 0.001
            vertical = np.zeros_like(unit)
            vertical[:, :, 2] = 1
            unit = np.where(within[:, :, None], vertical, unit)
            dep = np.where(within, need, dep)
        if kind == "handle" and not exact and variant not in ("C", "L", "N"):
            # Guide the proximal side of a wrapping finger around the bar's flank;
            # the old nearest-wall gradients can pull the two ends of one finger apart.
            original = np.array(read(dr / "patch.json")["surface_targets"])
            cy0 = (original[:, 1].min() + original[:, 1].max()) / 2
            cx0 = np.median(original[:, 0])
            r0 = np.ptp(original[:, 1]) / 2 - 0.0008
            delta = pts[:, :, :2] - [cx0, cy0]
            rad = np.linalg.norm(delta, axis=2)
            near = (rad < r0 + 0.0008) & (z > 0.23 * H) & (z < 0.76 * H)
            tangent = np.array([1.0, 0.0] if variant in ("G", "I") else [-1.0, 0.0])
            normal = np.zeros_like(pts)
            normal[:, :, :2] = tangent
            desired = r0 - delta @ tangent
            unit = np.where(near[:, :, None], normal, unit)
            dep = np.where(near, desired + 0.0004, dep)
        if exact:
            uvw = ((pts - origin) / voxel).transpose(2, 0, 1)
            sdf = map_coordinates(grid, uvw, order=1, mode="constant")
            mask = (sdf > 0) & (sdf > dep)
            localgrad = -np.stack(
                [
                    map_coordinates(gg, uvw, order=1, mode="constant")
                    for gg in gradients
                ],
                2,
            )
            localgrad /= np.maximum(
                1e-6, np.linalg.norm(localgrad, axis=2, keepdims=True)
            )
            unit = np.where(mask[:, :, None], localgrad, unit)
            dep = np.maximum(dep, sdf)
        selected = []
        bones = []
        for bb, idx in zip(allids, groups):
            # Retain independent contacts on each local surface; a curved finger can cross two walls.
            for which in range(3):
                if which == 0:
                    v = dep[:, idx]
                elif which == 1:
                    v = np.where(unit[:, idx, 1] > 0.35, dep[:, idx], -100)
                else:
                    v = np.where(unit[:, idx, 1] < -0.35, dep[:, idx], -100)
                selected.append(idx[v.argmax(1)])
                bones.append(mapping[bb])
        index = np.stack(selected, 1)
        bones = np.array(bones)
        normal = unit[ix[:, None], index]
        xyz = pts[ix[:, None], index]
        pressure = dep[ix[:, None], index]
        mask = pressure > -0.001
        world = xyz @ T[:, :3, :3].transpose(0, 2, 1) + T[:, None, :3, 3]
        body = ((world - pos[:, bones])[:, :, None, :] @ rot[:, bones])[:, :, 0, :]
        nw = normal @ T[:, :3, :3].transpose(0, 2, 1)
        threshold = (world * nw).sum(2) + pressure + 0.0007
        return bones, body, nw, threshold, mask

    source_pad = skin_points(RUN, side, g)[:, slots]
    targets = goal @ T[:, :3, :3].transpose(0, 2, 1) + T[:, None, :3, 3]
    targets = source_pad * (1 - bl[:, None, None]) + targets * bl[:, None, None]
    localized = variant in ("L", "M", "N")
    if localized:
        report = np.load(ROOT / "audit" / k / (seed + "-geometry.npz"))
        dep = report["skin_depth_m"]
        bad = np.flatnonzero(dep > 0.0022)
        region = (
            np.exp(-0.5 * ((fr[:, None] - bad[None, :]) / 4.0) ** 2).max(1)
            if len(bad)
            else np.zeros(n)
        )
        # Keep a proven grasp frozen where the witnesses are already clear. During approach
        # the fingertips may open and move aside; only the verified contact phase is constrained.
        targets = source_pad.copy()
    if exact:
        # Constrain actual distal skin witnesses on the assigned side of the handle.
        world = skin_points(RUN, side, g, slice(None))
        local = world @ inv[:, :3, :3].transpose(0, 2, 1) + inv[:, None, :3, 3]
        finger_targets = []
        finger_offsets = []
        m0, r0, p0 = fk(start)
        for jj, slot in enumerate(slots):
            finger = fingers[slot]
            indices = np.flatnonzero(dom == finger.js[-1])
            point = local[:, indices]
            goal_i = goal[jj]
            err = point - goal_i
            score = (
                np.linalg.norm(err, axis=2)
                + abs(err[:, :, 1]) * 1.4
                + abs(err[:, :, 0]) * 0.5
            )
            sel = indices[score.argmin(1)]
            bone = digit_j[slot]
            landmark = world[ix, sel]
            finger_offsets.append(
                ((landmark - p0[:, bone])[:, None, :] @ r0[:, bone])[:, 0]
            )
            at = goal_i @ T[:, :3, :3].transpose(0, 2, 1) + T[:, :3, 3]
            finger_targets.append(landmark * (1 - bl[:, None]) + at * bl[:, None])
        finger_offsets = np.stack(finger_offsets, 1)
        finger_targets = np.stack(finger_targets, 1)
    for step in range(95 if variant != "C" else 68):
        if step % 3 == 0:
            bones, body, normal, threshold, mask = get_witness(*fk(q))

        def residual(q):
            m, r, p = fk(q)
            pads = (
                p[:, digit_j]
                + (r[:, digit_j] @ pad_offset[None, :, :, None])[:, :, :, 0]
            )
            skin = p[:, bones] + (r[:, bones] @ body[:, :, :, None])[:, :, :, 0]
            pen = np.maximum(0, threshold - (skin * normal).sum(2)) * mask
            if exact:
                actual = (
                    p[:, digit_j[slots]]
                    + (r[:, digit_j[slots]] @ finger_offsets[:, :, :, None])[:, :, :, 0]
                )
                return np.c_[
                    ((actual - finger_targets) * 12).reshape(n, -1),
                    pen * 13,
                    pen.max(1) * 10,
                    (q - start) * 0.032,
                ]
            return np.c_[
                (
                    (pads[:, slots] - targets)
                    * (
                        np.where((fr >= b) & (fr < e), 9.0, 0.7)[:, None, None]
                        if localized
                        else 9.0
                    )
                ).reshape(n, -1),
                pen * 10,
                pen.max(1) * 8,
                (q - start) * 0.030,
            ]

        v = residual(q)
        J = np.stack([(residual(q + di * 0.00004) - v) / 0.00004 for di in eye], 2)
        jt = J.transpose(0, 2, 1)
        grad = (jt @ v[:, :, None])[:, :, 0] + (temporal @ q.ravel()).reshape(n, dim)
        A = (
            sparse.bsr_matrix(
                (jt @ J + eye * 0.007, np.arange(n), np.arange(n + 1)),
                shape=(n * dim, n * dim),
            ).tocsr()
            + temporal
        )
        block = ((q < lo + 0.00003) & (grad > 0)) | ((q > hi - 0.00003) & (grad < 0))
        ms = sparse.diags((~block).ravel().astype(float))
        dq = spsolve(
            (ms @ A @ ms + sparse.diags(block.ravel().astype(float))).tocsc(),
            (-grad * ~block).ravel(),
        ).reshape(n, dim)
        q = (q + 0.68 * dq / np.maximum(1, abs(dq).max(1) / 0.055)[:, None]).clip(
            lo, hi
        )
    q = gaussian_filter1d(q, 0.85, axis=0, mode="nearest")
    q = start + (q - start) * region[:, None] if localized else q
    pose[:, ids, :3, :3] = rest @ fk(q)[0]
    dst = ROOT / "trials" / variant / k
    dst.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dst / "worker.npz", **d)
    recipe.update(
        variant=variant,
        parent_trial=seed,
        parent_sha256=digest(ROOT / "trials" / seed / k / "worker.npz"),
        method="Bounded whole-arm and digit IK with native skin collision witnesses",
    )
    write(dst / "recipe.json", recipe)


if __name__ == "__main__":
    clear(*sys.argv[1:])
