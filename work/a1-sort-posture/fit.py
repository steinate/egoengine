"""Bounded shoulder and elbow retargeting with a relaxed, camera-clear standby pose."""

from surface import *
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from joints import exp, logrot, geo, measure
from replan import euler, axis
from joint_axes import evaluate
from shoulder import humeral
import hashlib


def smooth(v):
    a = np.clip(v, 0, 1)
    return a**3 * (10 + a * (-15 + 6 * a))


def deg(v):
    return np.deg2rad(v)


def params(h, l, ids):
    rr = h.rest[ids, :3, :3].swapaxes(1, 2) @ l[:, ids, :3, :3]
    return np.column_stack(
        (
            euler(rr[:, 0], "XZY")[:, :2],
            logrot(rr[:, 1]),
            euler(rr[:, 2], "XYZ")[:, :2],
            euler(rr[:, 3], "YXZ"),
        )
    )


def mats(q):
    return np.stack(
        (
            axis(0, q[:, 0]) @ axis(2, q[:, 1]),
            exp(q[:, 2:5]),
            axis(0, q[:, 5]) @ axis(1, q[:, 6]),
            axis(1, q[:, 7]) @ axis(0, q[:, 8]) @ axis(2, q[:, 9]),
        ),
        1,
    )


lo = deg([-10, -24, -155, -155, -155, 3, -81, -45, -21, -41])
hi = deg([38, 24, 155, 155, 155, 143, 81, 45, 21, 41])


def arm(h, l, g, s):
    ids = [h.idx(s + "_" + a) for a in ("Clavicle", "Upperarm", "Forearm", "Hand")]
    rest = h.rest[ids, :3, :3]
    parent = g[:, h.parents[ids[0]]]
    links = l[:, ids][:, :, :3, 3]

    def fw(q):
        R = parent[:, :3, :3]
        p = parent[:, :3, 3]
        rot = mats(q)
        pos = []
        for j in range(4):
            p = p + (R @ links[:, j, :, None])[:, :, 0]
            pos.append(p)
            R = R @ rest[j] @ rot[:, j]
        return p, R, pos

    return ids, fw


def envelope(fr, ev, k, s):
    edges = [(e["start"] - 14, e["end_exclusive"] + 7) for e in ev if e["side"] == s]
    if k.endswith("2l2r") and s == "R":
        edges.append((386, 406))
    w = np.zeros(len(fr))
    for b, z in edges:
        w = np.maximum(w, smooth((fr - b + 58) / 58) * smooth((z + 53 - fr) / 53))
    return w


def compensate(h, l, g, s, baseline, offset):
    ids, fw = arm(h, l, g, s)
    q0 = params(h, l, ids)
    q = q0.copy()
    p0 = baseline[:, ids[3], :3, 3]
    R0 = baseline[:, ids[3], :3, :3]
    bone = h.rest[ids[2], :3, 3]
    bone = bone / np.linalg.norm(bone)

    def cost(q, reg):
        p, R, b = fw(q)
        v = q[:, 2:5]
        ang = np.linalg.norm(v, axis=1)
        twist = 2 * np.arctan2(
            (v @ bone) * np.sinc(ang / (2 * np.pi)) * 0.5, np.cos(ang / 2)
        )
        return np.c_[
            (p - p0) * 40,
            (R - R0).reshape(-1, 9) * 2.0,
            (q - q0) * reg,
            np.maximum(ang - deg(154.7), 0) * 6,
            np.maximum(abs(twist) - deg(89.3), 0) * 6,
        ]

    I = np.eye(10)
    for i in range(75):
        reg = 0.13 if i < 20 else 0.023 if i < 40 else 0.002
        v = cost(q, reg)
        J = np.stack([(cost(q + a * 2e-5, reg) - v) / 2e-5 for a in I], 2)
        jt = J.swapaxes(1, 2)
        grad = (jt @ v[:, :, None])[:, :, 0]
        freeze = ((q <= lo + 1e-5) & (grad > 0)) | ((q >= hi - 1e-5) & (grad < 0))
        # Re-solve the constrained least squares with binding parameter columns removed.
        J = J * (~freeze)[:, None]
        jt = J.swapaxes(1, 2)
        delta = np.linalg.solve(
            jt @ J + I * (0.018 if i < 45 else 0.001), -(jt @ v[:, :, None])
        )[:, :, 0]
        q = np.clip(
            q + delta / np.maximum(1, np.max(abs(delta), axis=1)[:, None] / 0.105),
            lo,
            hi,
        )
    p, R, _ = fw(q)
    return q, np.linalg.norm(p - p0, axis=1) * 1000
