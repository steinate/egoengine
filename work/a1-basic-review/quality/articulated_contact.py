"""Refit a demonstrated hook or rotation with bounded native joints and explicit surrounding CAD."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from quality import ArmSkin, Human, project_params, tensor, write, RUN
from scene_contacts import geometry, field, surface
from solve_hoi import sdf
from stabilize import smoothed

TASKS = {
    "drawer": ("pull_the_storagefurniture_left_arm_bottom", "drawer-rim", "L"),
    "knob": ("rotate_the_left_hearth_right_arm_clockwise", "knob", "R"),
}


def fit(task, out, iterations):
    key, version, side = TASKS[task]
    prior = RUN / "a1-hoi-refinement/three-task" / version
    d = dict(np.load(prior / "worker.npz"))
    info = json.loads((prior / "retarget.json").read_text())
    c = info["contacts"][0]
    b, e = c["start"], c["end_exclusive"]
    parts, table, _ = geometry(key)
    subject = Human()
    local = d["local"].copy()
    out.mkdir(parents=True, exist_ok=True)
    geom = {}
    for name, (tri, M) in parts.items():
        grid, lo, hi = field(
            tri, RUN / "a1-hoi-refinement" / key / (name + "-solid-sdf.npz")
        )
        geom[name] = (tensor(grid)[None, None], tensor(lo), tensor(hi), tensor(M))
    surface_points, _ = surface(parts["link0"][0], 150000)
    tree = cKDTree(surface_points)
    obj = geom["link0"][-1]
    result = {}
    for s in [side, "R" if side == "L" else "L"]:
        hand = ArmSkin(subject, s, local, d["world_transform"], True)
        original, g = hand.vertices(coef=hand.coeff[:, :5])
        raw = hand.params()
        ref = project_params(raw)
        original_skin, _ = hand.vertices()
        rng = np.random.default_rng(919)
        indices = []
        for bone in np.unique(hand.dom):
            ids = np.flatnonzero(hand.dom == bone)
            indices.extend(rng.choice(ids, min(len(ids), 50), replace=False))
        indices = np.unique(indices)
        anchors = []
        chosen = []
        if s == side:
            mid = (b + e) // 2
            p = (
                ((original_skin[mid] - obj[mid, :3, 3]) @ obj[mid, :3, :3])
                .cpu()
                .numpy()
            )
            for digit in ["Thumb", "Index", "Mid"]:
                ids = np.flatnonzero(hand.dom == subject.idx(s + "_" + digit + "3"))
                dist, idx = tree.query(p[ids])
                best = dist.argsort()[:6]
                chosen.extend(ids[best])
                anchors.extend(surface_points[idx[best]])
        indices = np.unique(np.r_[indices, np.array(chosen, dtype=int)])
        ix = np.searchsorted(indices, chosen)
        coef = hand.coeff[:, indices].contiguous()
        wrist = hand.ids[subject.idx(s + "_Hand")]
        target = g[:, wrist].detach()
        wt = tensor(np.clip((np.arange(len(local)) - b + 12) / 12, 0, 1))[:, None, None]
        wt[e:] = 0
        q = ref.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([q], lr=0.012)
        for i in range(iterations):
            if i in (iterations // 3, 2 * iterations // 3):
                # Add the currently deepest skin or cuff points from every frame,
                # including points between the sampled fingertips.
                with torch.no_grad():
                    witness = []
                    for first in range(0, len(local), 16):
                        sl = slice(first, first + 16)
                        dense, _ = hand.vertices(sl, project_params(q[sl]))
                        for G in geom.values():
                            gap = sdf(dense, (*G[:3], G[-1][sl]))
                            witness.extend(gap.argmin(1).cpu().tolist())
                    indices = np.unique(np.r_[indices, witness])
                    ix = np.searchsorted(indices, chosen)
                    coef = hand.coeff[:, indices].contiguous()
            bounded = project_params(q)
            v, g = hand.vertices(q=bounded, coef=coef)
            wrist_g = g[:, wrist]
            loss = 3.5 * (wrist_g[:, :3, 3] - target[:, :3, 3]).square().sum(1).mean()
            loss += 0.004 * (wrist_g[:, :3, :3] - target[:, :3, :3]).square().mean()
            loss += 0.0005 * (bounded - ref).square().mean()
            loss += (
                0.065 * (bounded[2:] - 2 * bounded[1:-1] + bounded[:-2]).square().mean()
            )
            for name, G in geom.items():
                distances = sdf(v, G)
                margin = 0.003 if name == "housing" or s != side else 0.0015
                margin_t = torch.full((len(v), 1), margin, device=v.device)
                margin_t[: min(9, b)] = 0.009
                violation = F.relu(margin_t - distances)
                loss += (
                    60 * violation.amax(1).square().mean()
                    + 8 * violation.square().mean()
                )
            loss += 60 * F.relu(table + 0.003 - v[:, :, 2]).amax(1).square().mean()
            if anchors:
                pad = (v[:, ix] - obj[:, None, :3, 3]) @ obj[:, :3, :3]
                loss += (
                    21
                    * ((pad - tensor(np.array(anchors))[None]) * wt)
                    .square()
                    .sum(2)
                    .mean()
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                q.copy_(project_params(q))
        bounded = tensor(smoothed(subject, hand, q.detach().cpu().numpy()))
        local[:, hand.js, :3, :3] = hand.rotations(bounded).detach().cpu().numpy()
        stats = {}
        with torch.no_grad():
            for name, G in geom.items():
                ranges = []
                for a in range(0, len(local), 18):
                    sl = slice(a, a + 18)
                    v, _ = hand.vertices(sl, bounded[sl])
                    ranges.extend(sdf(v, (*G[:3], G[-1][sl])).amin(1).cpu().numpy())
                stats[name + "_min_mm"] = float(np.min(ranges) * 1000)
                stats[name + "_opening_mm"] = float(np.min(ranges[:9]) * 1000)
            v, _ = hand.vertices(q=bounded)
            stats["table_min_mm"] = float((v[:, :, 2].min() - table) * 1000)
            stats["table_opening_mm"] = float((v[:9, :, 2].min() - table) * 1000)
        R = local[:, hand.js, :3, :3]
        step = (
            Rotation.from_matrix(
                (R[:-1].transpose(0, 1, 3, 2) @ R[1:]).reshape(-1, 3, 3)
            )
            .as_rotvec()
            .reshape(len(R) - 1, -1, 3)
        )
        stats["max_step_deg"] = float(np.rad2deg(np.linalg.norm(step, axis=2).max()))
        stats["max_delta_step_deg"] = float(
            np.rad2deg(np.linalg.norm(np.diff(step, axis=0), axis=2).max())
        )
        result[s] = stats
    d["local"] = local
    np.savez_compressed(out / "worker.npz", **d)
    write(out / "retarget.json", info)
    result["worker_sha256"] = hashlib.sha256(
        (out / "worker.npz").read_bytes()
    ).hexdigest()
    write(out / "contact-audit.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("out", type=Path)
    p.add_argument("--iterations", type=int, default=170)
    args = p.parse_args()
    fit(args.task, args.out, args.iterations)
