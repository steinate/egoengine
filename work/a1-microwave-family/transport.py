"""Transport a verified native hand shape in the moving door's frame, solving the arm along its path."""

from common import *
from joints import exp, logrot
from replan import euler, axis, D
from scipy.spatial.transform import Rotation
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter1d


def transport(k, src, variant="I", rank="0"):
    dr = ROOT / "trials" / src / k
    cfg = read(dr / "recipe.json")
    rec = cfg["patch"].copy()
    s = rec["side"]
    T = np.load(ROOT / "profiles" / k / "model.npz")["T"]
    inv = np.linalg.inv(T)
    qa = np.load(ROOT / "audit" / k / (src + "-geometry.npz"))
    b, e = rec["window"]
    hits = qa["held_contacts"].sum(1)
    held = np.arange(b, e)
    depth = qa["skin_depth_m"]
    if variant.startswith("rigid"):
        depth = np.maximum(
            depth, np.load(ROOT / "audit" / k / (src + "-handle-shell.npz"))["depth_m"]
        )
    safe = depth[held] + 0.01 * (3 - hits)
    srcq = np.load(dr / "worker.npz")
    d = dict(srcq)
    h = Rig(RUN)
    l = d["local"]
    g = h.fk(l, d["world_transform"])
    n = len(l)
    fr = np.arange(n)
    if k == "close_the_microwave_part1":
        b = 0
    if k == "open_the_microwave_right_arm_part1":
        b = 76
    if k == "open_the_microwave_part1" and not variant.startswith("rigid"):
        e = n
    rec["window"] = [b, e]
    js = [h.idx(s + "_" + i) for i in ("Clavicle", "Upperarm", "Forearm", "Hand")]
    r = h.rest[js, :3, :3]
    link = l[:, js][:, :, :3, 3]
    parent = g[:, h.parents[js[0]]]
    w = g[:, js[-1]].astype("d")
    # Among good patches, select a low-penetration pose close to the middle of the pull.
    ordering = np.argsort(
        safe + 0.00018 * abs(held - np.median(held)) / max(1, len(held))
    )
    frame = held[ordering[min(int(rank), len(held) - 1)]]
    grip = inv[frame] @ w[frame]
    world = T @ grip

    def ramp(x):
        x = np.clip(x, 0, 1)
        return x * x * (3 - 2 * x)

    blend = ramp((fr - b + 40) / 34) * ramp((e + 44 - fr) / 40)
    gap = np.maximum(0, np.maximum(b - fr, fr - e + 1))
    # Approach from above the upper rim; for a protruding bar approach normal to the door front.
    normal = T[:, :3, 1]
    withdraw = (
        (np.array([0.0, 0.0, 0.12]) + normal * 0.018)
        if rec["kind"] == "rim"
        else normal * 0.090 + np.array([0.0, 0.0, 0.033])
    )
    clearance = withdraw * ramp(gap / 22)[:, None]
    targetp = (
        w[:, :3, 3] * (1 - blend[:, None])
        + (world[:, :3, 3] + clearance) * blend[:, None]
    )
    targetr = (
        exp(logrot(world[:, :3, :3] @ w[:, :3, :3].transpose(0, 2, 1)) * blend[:, None])
        @ w[:, :3, :3]
    )
    fingerjs = [
        h.idx(s + "_" + name + str(j))
        for name in ["Thumb", "Index", "Mid", "Ring", "Pinky"]
        for j in (1, 2, 3)
    ]
    mat = l[:, fingerjs, :3, :3].copy()
    mat = exp(logrot(mat[frame] @ mat.swapaxes(-1, -2)) * blend[:, None, None]) @ mat
    l[:, fingerjs, :3, :3] = mat
    rr = r.transpose(0, 2, 1) @ l[:, js, :3, :3]
    q = np.c_[
        euler(rr[:, 0], "XZY")[:, :2],
        logrot(rr[:, 1]),
        euler(rr[:, 2], "XYZ")[:, :2],
        euler(rr[:, 3], "YXZ"),
    ]
    qref = q.copy()
    lo = np.array([-10, -24, -155, -155, -155, 3, -80, -44, -20, -40]) * D
    hi = np.array([37, 24, 155, 155, 155, 142, 80, 44, 20, 40]) * D
    I = sparse.eye(n, format="csr")
    v = I[1:] - I[:-1]
    acc = v[1:] - v[:-1]
    temporal = sparse.kron(
        0.05 * v.T @ v + 0.45 * acc.T @ acc, sparse.eye(10), format="csr"
    )
    bone = h.rest[js[2], :3, 3].copy()
    bone /= np.linalg.norm(bone)
    eye = np.eye(10)

    def fk(q):
        mats = np.stack(
            [
                axis(0, q[:, 0]) @ axis(2, q[:, 1]),
                exp(q[:, 2:5]),
                axis(0, q[:, 5]) @ axis(1, q[:, 6]),
                axis(1, q[:, 7]) @ axis(0, q[:, 8]) @ axis(2, q[:, 9]),
            ],
            1,
        )
        p = parent[:, :3, 3]
        rot = parent[:, :3, :3]
        joints = []
        for j in range(4):
            p = p + (rot @ link[:, j, :, None])[:, :, 0]
            rot = rot @ r[j] @ mats[:, j]
            joints.append(p)
        return mats, p, rot, joints

    def err(q):
        mats, p, R, joints = fk(q)
        sh = Rotation.from_matrix(mats[:, 1]).as_quat()
        tw = abs(
            (2 * np.arctan2(sh[:, :3] @ bone, sh[:, 3]) + np.pi) % (2 * np.pi) - np.pi
        )
        return np.c_[
            (p - targetp) * 16,
            (R - targetr).reshape(n, 9) * 1.35,
            (q - qref) * 0.025,
            (joints[2] - g[:, js[2], :3, 3]) * 0.25,
            np.maximum(tw - 65 * D, 0),
            np.maximum(np.linalg.norm(q[:, 2:5], axis=1) - 148 * D, 0),
            np.maximum(np.linalg.norm(q[:, :2], axis=1) - 42.8 * D, 0),
        ]

    for i in range(85):
        val = err(q)
        j = np.stack([(err(q + 0.00004 * di) - val) / 0.00004 for di in eye], 2)
        jt = j.transpose(0, 2, 1)
        grad = (jt @ val[:, :, None])[:, :, 0] + (temporal @ q.ravel()).reshape(n, 10)
        A = (
            sparse.bsr_matrix(
                (jt @ j + eye * 0.001, np.arange(n), np.arange(n + 1)),
                shape=(n * 10, n * 10),
            ).tocsr()
            + temporal
        )
        block = ((q < lo + 0.00003) & (grad > 0)) | ((q > hi - 0.00003) & (grad < 0))
        mask = sparse.diags((~block).ravel().astype(float))
        step = spsolve(
            (mask @ A @ mask + sparse.diags(block.ravel().astype(float))).tocsc(),
            (-grad * ~block).ravel(),
        ).reshape(n, 10)
        q = (q + 0.8 * step / np.maximum(1, abs(step).max(1) / 0.14)[:, None]).clip(
            lo, hi
        )
    l[:, js, :3, :3] = r @ fk(q)[0]
    dst = ROOT / "trials" / variant / k
    dst.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dst / "worker.npz", **d)
    cfg.update(
        variant=variant,
        parent_trial=src,
        parent_sha256=digest(dr / "worker.npz"),
        patch=rec,
        anchor_frame=int(frame),
        anchor_rank=int(rank),
        wrist_in_door_frame=grip.tolist(),
        method="Rigid door-frame transport of a verified native grip with bounded arm IK and obstacle clearance",
    )
    write(dst / "recipe.json", cfg)


if __name__ == "__main__":
    transport(*sys.argv[1:])
