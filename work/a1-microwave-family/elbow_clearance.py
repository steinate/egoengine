"""Move the elbow around a secondary sightline in the redundancy of a fixed world wrist."""

from common import *
from replan import axis, euler, D
from joints import logrot, exp
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


def solve(k, src, tag):
    dr = ROOT / "trials" / src / k
    rec = read(dr / "recipe.json")
    p = rec["patch"]
    s = p["side"]
    h = Rig(RUN)
    d = dict(np.load(dr / "worker.npz"))
    l = d["local"]
    g = h.fk(l, d["world_transform"])
    n = len(l)
    js = [h.idx(s + "_" + a) for a in ("Clavicle", "Upperarm", "Forearm", "Hand")]
    r = h.rest[js, :3, :3]
    link = l[:, js][:, :, :3, 3]
    parent = g[:, h.parents[js[0]]]
    T = np.load(ROOT / "profiles" / k / "model.npz")["T"]
    goal = (T[:, :3, :3] @ np.mean(p["surface_targets"], axis=0)) + T[:, :3, 3]
    cameras = [
        np.load(REG / k / "views" / v / "extrinsics.npz")["T_world_from_camera_cv"][
            :, :3, 3
        ]
        for v in ("aligned", "eyes")
    ]
    r0 = r.transpose(0, 2, 1) @ l[:, js, :3, :3]
    q = np.c_[
        euler(r0[:, 0], "XZY")[:, :2],
        logrot(r0[:, 1]),
        euler(r0[:, 2], "XYZ")[:, :2],
        euler(r0[:, 3], "YXZ"),
    ]
    seed = q.copy()
    eye = np.eye(10)
    lo = np.array([-10, -24, -155, -155, -155, 3, -79, -42, -20, -39]) * D
    hi = np.array([36, 24, 155, 155, 155, 142, 79, 42, 20, 39]) * D
    bone = h.rest[js[2], :3, 3].copy()
    bone /= np.linalg.norm(bone)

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
        pt = parent[:, :3, 3]
        R = parent[:, :3, :3]
        pos = []
        for i in range(4):
            pt = pt + (R @ link[:, i, :, None])[:, :, 0]
            R = R @ r[i] @ m[:, i]
            pos.append(pt)
        return m, pos, R

    _, (_, sh, el, w), orig = fk(q)

    def err(q):
        m, (_, S, E, W), R = fk(q)
        cloud = np.stack(
            [E * a + S * (1 - a) for a in np.linspace(0.25, 1, 5)]
            + [W * a + E * (1 - a) for a in np.linspace(0.1, 0.94, 9)],
            1,
        )
        margin = []
        for cam in cameras:
            v = goal - cam
            v /= np.linalg.norm(v, axis=1)[:, None]
            delta = cloud - goal[:, None]
            along = (delta * v[:, None]).sum(2)
            outside = np.linalg.norm(delta - along[:, :, None] * v[:, None], axis=2)
            dist = np.hypot(outside, along.clip(0))
            margin.append(
                np.maximum(
                    0, np.r_[np.full(5, 0.11), np.linspace(0.105, 0.058, 9)] - dist
                )
            )
        quat = Rotation.from_matrix(m[:, 1]).as_quat()
        tw = abs(
            (2 * np.arctan2(quat[:, :3] @ bone, quat[:, 3]) + np.pi) % (2 * np.pi)
            - np.pi
        )
        return np.c_[
            (W - w) * 70,
            (R - orig).reshape(n, 9) * 6,
            (q - seed) * 0.02,
            margin[0] * 5,
            margin[1] * 5,
            np.maximum(tw - 62 * D, 0),
            np.maximum(np.linalg.norm(q[:, 2:5], axis=1) - 147 * D, 0),
        ]

    I = sparse.eye(n, format="csr")
    vel = I[1:] - I[:-1]
    acc = vel[1:] - vel[:-1]
    temporal = sparse.kron(0.3 * vel.T @ vel + 1.2 * acc.T @ acc, eye, format="csr")
    for _ in range(90):
        a = err(q)
        J = np.stack([(err(q + x * 0.00003) - a) / 0.00003 for x in eye], 2)
        jt = J.transpose(0, 2, 1)
        grad = (jt @ a[:, :, None])[:, :, 0] + (temporal @ (q - seed).ravel()).reshape(
            n, 10
        )
        A = (
            sparse.bsr_matrix(
                (jt @ J + eye * 0.003, np.arange(n), np.arange(n + 1)),
                shape=(10 * n, 10 * n),
            ).tocsr()
            + temporal
        )
        block = ((q <= lo + 0.00003) & (grad > 0)) | ((q >= hi - 0.00003) & (grad < 0))
        mask = sparse.diags((~block).ravel().astype(float))
        dq = spsolve(
            (mask @ A @ mask + sparse.diags(block.ravel().astype(float))).tocsc(),
            -(grad * ~block).ravel(),
        ).reshape(q.shape)
        q = (q + 0.8 * dq / np.maximum(1, abs(dq).max(1) / 0.08)[:, None]).clip(lo, hi)
    l[:, js, :3, :3] = r @ fk(q)[0]
    dest = ROOT / "trials" / tag / k
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "worker.npz", **d)
    rec.update(
        variant=tag,
        parent_trial=src,
        parent_sha256=digest(dr / "worker.npz"),
        secondary_view="aligned",
    )
    write(dest / "recipe.json", rec)


if __name__ == "__main__":
    solve(*sys.argv[1:])
