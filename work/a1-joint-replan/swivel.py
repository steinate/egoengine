"""Choose a continuous elbow swivel and distribute roll along the forearm."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from joints import exp, logrot
from replan import axis, euler, D


def choose(q, rig, js, ref, rest, side):
    c, u, f, w = js
    S = ref[:, u, :3, 3]
    W = ref[:, w, :3, 3]
    E = ref[:, f, :3, 3]
    arm = W - S
    arm /= np.maximum(np.linalg.norm(arm, axis=1, keepdims=True), 1e-8)
    parent = ref[:, c, :3, :3]
    H = ref[:, w, :3, :3]
    angles = np.arange(-160, 161, 8) * D
    n = len(W)
    G = len(angles)
    stack = []
    cost = []
    for angle in angles:
        turn = exp(arm * angle)
        new_u = turn @ ref[:, u, :3, :3]
        q_u = logrot(rest[1].T @ parent.swapaxes(1, 2) @ new_u)
        flex = q[:, 5]
        new_f = new_u @ rest[2] @ axis(0, flex)
        hand_rel = rest[3].T @ new_f.swapaxes(1, 2) @ H
        hand = euler(hand_rel, "YXZ")
        roll = np.clip(hand[:, 0] * 0.80, -80 * D, 80 * D)
        wrist = euler(rest[3].T @ axis(1, -roll) @ new_f.swapaxes(1, 2) @ H, "YXZ")
        coords = np.column_stack([q[:, :2], q_u, flex, roll, wrist])
        stack.append(coords)
        exceed = np.maximum(0, abs(wrist) - np.array([42, 19, 38]) * D)
        # Preserve elbow side by softly following the native elbow when feasible.
        new_e = (turn @ (E - S)[:, :, None])[..., 0] + S
        cost.append(
            120 * np.sum(exceed**2, axis=1)
            + 35 * np.maximum(0, np.linalg.norm(q_u, axis=1) - 151 * D) ** 2
            + 0.04 * (roll**2)
            + 0.05 * np.sum(wrist**2, axis=1)
            + 0.04 * angle**2
            + 0.25 * np.sum((new_e - E) ** 2, axis=1)
        )
    costs = np.stack(cost, axis=1)
    stack = np.stack(stack, axis=1)
    pred = np.zeros((n, G), int)
    dp = costs[0]
    penalty = 2.7 * (angles[:, None] - angles[None, :]) ** 2
    for i in range(1, n):
        v = dp[:, None] + penalty
        pred[i] = v.argmin(0)
        dp = costs[i] + v.min(0)
    idx = np.zeros(n, int)
    idx[-1] = dp.argmin()
    for i in range(n - 1, 0, -1):
        idx[i - 1] = pred[i, idx[i]]
    return stack[np.arange(n), idx]
