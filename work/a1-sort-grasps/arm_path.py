"""Temporally coupled native arm IK, adapted from the bounded door-transport solver."""

import numpy as np
from joints import exp, logrot
from replan import euler, axis, D
from scipy.spatial.transform import Rotation
from scipy import sparse
from scipy.sparse.linalg import spsolve


def solve_arm(h, l, g, s, targetp, targetr):
    n = len(l)
    js = [h.idx(s + "_" + i) for i in ("Clavicle", "Upperarm", "Forearm", "Hand")]
    r = h.rest[js, :3, :3]
    link = l[:, js][:, :, :3, 3]
    parent = g[:, h.parents[js[0]]]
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
        0.16 * v.T @ v + 2.5 * acc.T @ acc, sparse.eye(10), format="csr"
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

    for i in range(50):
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
