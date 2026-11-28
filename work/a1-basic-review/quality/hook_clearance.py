"""Route the thumb and hooking fingers around connected drawer-front boards on opposite sides."""

from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from stabilize import smoothed
from scene_contacts import field, geometry
from solve_hoi import sdf
from quality import RUN
from solid_refit import ArmSkin, Human, project_params, tensor, shutil


def fit(src, fixture, out, preload, temporal_weight):
    z = dict(np.load(src / "probe.npz"))
    d = dict(np.load(src / "worker.npz"))
    local = d["local"].copy()
    h = Human()
    a = ArmSkin(h, "L", local, d["world_transform"], True)
    side = tensor(z["axis"] / np.linalg.norm(z["axis"]))
    M = tensor(z["T"])
    up = M[0, :3, :3].T @ tensor([0.0, 0.0, 1.0])
    up = up - side * (up @ side)
    up = up / up.norm()
    cross = torch.linalg.cross(up, side)
    basis = torch.stack([side, cross, up], 1)
    boxes = []
    for k, vertices in z.items():
        if k.startswith("obj_"):
            v = tensor(vertices) @ basis
            extent = v.amax(0) - v.amin(0)
            if extent[0] < 0.025 and extent[1] > 0.10 and extent[2] > 0.055:
                boxes.append((v.amin(0), v.amax(0)))
    if not boxes:
        raise ValueError("no transverse front boards")
    # A drawer also has a transverse rear wall. Keep only the panel(s)
    # adjoining the outward face, which the demonstrated hand reaches.
    front = max(float(hi[0]) for lo, hi in boxes)
    boxes = [(lo, hi) for lo, hi in boxes if front - float(hi[0]) < 0.025]
    key = "pull_the_storagefurniture_left_arm_bottom"
    parts, _, _ = geometry(key)
    housing, Mh = parts["housing"]
    grid, lo, hi = field(
        housing, RUN / "a1-hoi-refinement" / key / "housing-solid-sdf.npz"
    )
    fixed = (tensor(grid)[None, None], tensor(lo), tensor(hi), tensor(Mh))
    # Positive points outward along the pull axis. Route the pulp and all three
    # phalanges of the hooking fingers behind the panel; the thumb stays outside.
    inside = np.array(
        [
            int(
                j >= 0
                and any(f in h.short[j] for f in ["Index", "Mid", "Ring", "Pinky"])
            )
            for j in a.dom
        ],
        bool,
    )
    reference = project_params(a.params())
    q = reference.clone().requires_grad_(True)
    opt = torch.optim.Adam([q], lr=0.003)
    rng = np.random.default_rng(2026)
    indices = np.unique(np.r_[np.arange(5), rng.choice(len(a.dom), 450, replace=False)])

    def gaps(v, ids):
        p = ((v - M[:, None, :3, 3]) @ M[:, :3, :3]) @ basis
        pull_side = torch.as_tensor(inside[ids], device=v.device)
        gs = []
        for lo, hi in boxes:
            fore = torch.where(pull_side, lo[0] - p[:, :, 0], p[:, :, 0] - hi[0])
            boundary = torch.stack(
                [
                    fore,
                    p[:, :, 1] - hi[1],
                    lo[1] - p[:, :, 1],
                    p[:, :, 2] - hi[2],
                    lo[2] - p[:, :, 2],
                ],
                2,
            )
            gs.append(boundary.amax(2))
        return torch.stack(gs, 2).amin(2)

    distal = [
        np.flatnonzero(a.dom == h.idx("L_" + digit + "3"))
        for digit in ("Thumb", "Index", "Mid")
    ]
    frame_weight = tensor(
        np.clip((np.arange(len(local)) - int(z["b"]) + 16) / 16, 0, 1)
    )
    frame_weight[int(z["e"]) :] = 0
    for epoch in range(8):
        with torch.no_grad():
            all_v, _ = a.vertices(q=q)
            allgap = gaps(all_v, np.arange(len(a.dom)))
            active = np.unique(allgap.topk(5, largest=False).indices.cpu().numpy())
            indices = np.unique(np.concatenate([indices, active, *distal]))
        coef = a.coeff[:, indices].contiguous()
        for it in range(40):
            bounded = project_params(q)
            v, _ = a.vertices(q=bounded, coef=coef)
            dist = gaps(v, indices)
            pen = F.relu(-preload - dist)
            target, _ = a.vertices(q=reference, coef=a.coeff[:, :5])
            loss = (
                350 * pen.amax(1).square().mean()
                + 30 * pen.square().mean()
                + 50 * pen.max().square()
            )
            patch = ((v - M[:, None, :3, 3]) @ M[:, :3, :3]) @ basis
            for finger, members in enumerate(distal):
                pulp = patch[:, np.searchsorted(indices, members)]
                distances = []
                for lo, hi in boxes:
                    face = hi[0] if finger == 0 else lo[0]
                    # Skip internal coincident board faces. The frontmost board
                    # is reachable by the thumb, the innermost by the curled fingers.
                    if (
                        finger == 0
                        and float(face)
                        < max(float(pair[1][0]) for pair in boxes) - 0.001
                    ):
                        continue
                    if (
                        finger != 0
                        and float(face)
                        > min(float(pair[0][0]) for pair in boxes) + 0.001
                    ):
                        continue
                    normal = pulp[:, :, 0] - face
                    uv = torch.maximum(
                        lo[1:] - pulp[:, :, 1:], pulp[:, :, 1:] - hi[1:]
                    ).clamp(min=0)
                    distances.append(normal.square() + uv.square().sum(2))
                ds = torch.stack(distances, 2).amin(2)
                near = ds.topk(8, largest=False).values
                loss += 45 * (near.mean(1) * frame_weight).mean()
            loss += 80 * F.relu(0.002 - sdf(v, fixed)).amax(1).square().mean()
            loss += (
                1.4 * (v[:, :5] - target).square().sum(2).mean()
                + 0.0004 * (bounded - reference).square().mean()
            )
            loss += (
                temporal_weight
                * (bounded[2:] - 2 * bounded[1:-1] + bounded[:-2]).square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                q.copy_(project_params(q))
        print(epoch, len(indices), float(pen.max()) * 1000, flush=True)
    q = tensor(smoothed(h, a, q.detach().cpu().numpy()))
    local[:, a.js, :3, :3] = a.rotations(q).detach().cpu().numpy()
    d["local"] = local
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "worker.npz", **d)
    shutil.copyfile(src / "retarget.json", out / "retarget.json")


if __name__ == "__main__":
    fit(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
        float(sys.argv[4]),
        float(sys.argv[5]) if len(sys.argv) > 5 else 0.12,
    )
