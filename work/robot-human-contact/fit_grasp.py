"""Native-skin adapter to ContactOpt contact kernels; one policy for every object.

No donor grasp, task names, human episode poses, or per-task finger offsets.
Four non-thumb fingers share three flexion variables. The target pair and
approach come exclusively from the source robot + object surface reference.
"""

from visual_policy import PROFILE
from joint_policy import POLICY, POLICY_SHA256
from thumb_model import axes as thumb_axes, project_torch as project_thumb

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F
from geometry import Skin, field_data, fk, hits
from contactopt_kernel import calculate_contact_capsule
from finger_collision import FingerCollision


def _solve_once(
    rig,
    skin,
    side,
    event,
    steps=800,
    context=None,
    prior=None,
    constraint_scale=1.0,
    warm_start=None,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tt = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)
    hinge_axes = thumb_axes(rig, skin, side)
    names = [s.split("/")[-1] for s in rig["names"]]
    ix = names.index
    rest = rig["rest"]
    parents = rig["parents"]
    w = ix(side + "_Hand")
    joints = [
        ix(side + "_" + d + str(j))
        for d in ["Thumb", "Index", "Mid", "Ring", "Pinky"]
        for j in [1, 2, 3]
    ]
    G = fk(rest[None], parents, np.eye(4))[0]
    relg = np.linalg.inv(G[w]) @ G
    original = skin.points(relg) * 0.001
    hand_anchors = np.stack([original[ids].mean(0) for ids in skin.tip[:2]])
    targets = np.asarray(event["anchors_object_local_m"])
    center = targets.mean(0)
    patch_radius_mm = float(
        min(20.0, 0.35 * np.linalg.norm(targets[1] - targets[0]) * 1000)
    )
    axis = targets[1] - targets[0]
    axis /= np.linalg.norm(axis)
    approach = np.asarray(event["approach_axis_object_local"])
    approach /= np.linalg.norm(approach)
    seed_axis = hand_anchors[1] - hand_anchors[0]
    seed_axis /= np.linalg.norm(seed_axis)
    seeds = []
    target_seeds = []
    flex_seeds = []
    for flip in [False, True]:
        A = targets[::-1].copy() if flip else targets
        direction = (A[1] - A[0]) / np.linalg.norm(A[1] - A[0])
        align = Rotation.align_vectors(direction[None], seed_axis[None])[0].as_matrix()
        for angle in np.arange(8) * np.pi / 4:
            r = Rotation.from_rotvec(axis * angle).as_matrix() @ align
            for flex in [[0.15, 0.2, 0.1], [0.6, 0.7, 0.4]]:
                H = np.eye(4)
                H[:3, :3] = r
                H[:3, 3] = center - r @ hand_anchors.mean(0)
                seeds.append(H)
                target_seeds.append(A)
                flex_seeds.append(flex)
    projected = None
    if prior is not None:
        from prior_to_worker import project, condition_on_robot_patch

        projected = condition_on_robot_patch(project(rig, skin, side, prior, targets))
        seeds = projected["H"]
        target_seeds = projected["targets"]
        flex_seeds = projected["parameters"][:, 9:]
    N = len(seeds)
    base = tt(np.stack(seeds))
    target = tt(np.stack(target_seeds))
    q = torch.zeros((N, 18), device=device, requires_grad=True)
    with torch.no_grad():
        q[:, 15:] = tt(flex_seeds)
        if projected is not None:
            q[:, 6:15] = tt(projected["parameters"][:, :9])
    q_prior = q.detach().clone()
    if warm_start is not None:
        initial = tt(warm_start)
        if initial.shape != q.shape or not torch.isfinite(initial).all():
            raise ValueError("Invalid static optimizer continuation state")
        with torch.no_grad():
            q.copy_(initial)
    with torch.no_grad():
        q[:, 6:15] = project_thumb(q[:, 6:15], hinge_axes)
        q[:, 15:] = torch.minimum(
            q[:, 15:].clamp_min(0), tt(np.deg2rad(POLICY["four_finger_shared_max"]))
        )
    I = torch.eye(3, device=device)

    def rot(v):
        x, y, z = v.unbind(-1)
        o = x * 0
        K = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(
            v.shape[:-1] + (3, 3)
        )
        a = torch.sqrt((v * v).sum(-1) + 1e-12)
        return (
            I
            + torch.sinc(a / torch.pi)[..., None, None] * K
            + 0.5 * torch.sinc(a / (2 * torch.pi))[..., None, None] ** 2 * (K @ K)
        )

    sign = -1 if side == "L" else 1

    def forward():
        flex = q[:, 15:, None].expand(-1, -1, 4).transpose(1, 2).reshape(N, 12)
        gr = torch.cat(
            [
                tt(rest[joints[:3], :3, :3])
                @ rot(project_thumb(q[:, 6:15], hinge_axes).reshape(N, 3, 3)),
                tt(rest[joints[3:], :3, :3])
                @ rot(torch.stack([flex * 0, flex * 0, sign * flex], -1)),
            ],
            1,
        )
        H = torch.eye(4, device=device).repeat(N, 1, 1)
        H[:, :3, :3] = rot(q[:, 3:6]) @ base[:, :3, :3]
        # Centimetre-scaled optimization variables let Adam explore the stated
        # 60 mm residual range within the fixed iteration budget. Millimetre
        # variables with lr=.01 could move at most 8 mm in 800 steps.
        H[:, :3, 3] = base[:, :3, 3] + q[:, :3] * 0.01
        g = {w: H}
        for j, jid in enumerate(joints):
            M = tt(rest[jid]).repeat(N, 1, 1)
            M[:, :3, :3] = gr[:, j]
            g[jid] = g[int(parents[jid])] @ M
        for jid in skin.bones:
            if int(jid) not in g:
                g[int(jid)] = H @ tt(relg[jid])
        mats = torch.stack([g[int(j)] for j in skin.bones], 1)
        v = tt(skin.coef) @ mats[:, :, :3, :].transpose(2, 3).reshape(N, -1, 3)
        return v, H, gr, g

    field = np.load(event["field"])
    _, sdf = field_data(event["field"])
    frames = np.unique(
        np.linspace(event["contact_start"], event["end_exclusive"] - 1, 5).astype(int)
    )
    target_transforms = tt(field["T"][frames])
    environment = []
    supports = (context or {}).get("supports", [])
    for path in (context or {}).get("fields", []):
        if path == event["field"]:
            continue
        other = np.load(path)
        if len(other["T"]) != len(field["T"]):
            raise ValueError("Scene object timeline mismatch")
        environment.append(
            (
                path,
                tt(other["dist"])[None, None],
                tt(other["lo"]),
                tt(other["hi"]),
                tt(other["T"][frames]),
            )
        )
    grid = tt(field["dist"])[None, None]
    lo = tt(field["lo"])
    hi = tt(field["hi"])

    def distance(v):
        xyz = 2 * (v - lo) / (hi - lo) - 1
        clip = xyz.clamp(-1, 1)
        d = F.grid_sample(
            grid.expand(N, -1, -1, -1, -1),
            clip[:, :, None, None],
            align_corners=True,
            padding_mode="border",
        ).reshape(N, -1)
        return d + torch.linalg.vector_norm((xyz - clip) * (hi - lo) / 2, dim=-1)

    # Fixed surface samples and normals for the unchanged ContactOpt capsule kernels.
    ijk = np.argwhere(abs(field["dist"]) < 0.0015)
    if not len(ijk):
        raise ValueError("Surface field has no samples near zero")
    ijk = ijk[np.linspace(0, len(ijk) - 1, min(512, len(ijk))).astype(int)]
    points = field["lo"] + ijk[:, ::-1] / (np.array(field["dist"].shape[::-1]) - 1) * (
        field["hi"] - field["lo"]
    )
    eps = 0.0005
    normals = np.stack(
        [
            (
                sdf((points + np.eye(3)[i] * eps) * 1000)
                - sdf((points - np.eye(3)[i] * eps) * 1000)
            )
            / (2 * eps * 1000)
            for i in range(3)
        ],
        1,
    )
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    points = tt(points)[None].expand(N, -1, -1)
    normals = tt(normals)[None].expand(N, -1, -1)
    tipids = np.concatenate(skin.tip[:2])
    tip_parts = [slice(0, len(skin.tip[0])), slice(len(skin.tip[0]), len(tipids))]
    opt = torch.optim.Adam([q], lr=0.01)
    self_collision = FingerCollision(rig, skin, side, device)
    for step in range(steps):
        opt.zero_grad()
        v, H, gr, g = forward()
        d = distance(v) * 1000
        penetration = torch.relu(0.3 - d)
        loss = (
            penetration.topk(32, dim=1).values.square().mean(1) * 5
            + penetration.amax(1).square() * 5
        )
        loss = loss * constraint_scale
        loss += 5 * constraint_scale * self_collision.penalty(v, g)
        world = (
            torch.einsum("fij,nvj->nfvi", target_transforms[:, :3, :3], v)
            + target_transforms[None, :, :3, 3][:, :, None]
        )
        for support in supports:
            low, high = tt(support["bounds"])
            box = (world - (low + high) / 2).abs() - (high - low) / 2
            sd = torch.linalg.vector_norm(box.clamp_min(0), dim=-1) + box.amax(
                -1
            ).clamp_max(0)
            collision = torch.relu(0.0003 - sd).reshape(N, -1) * 1000
            loss += (
                10
                * constraint_scale
                * (
                    collision.topk(32, dim=1).values.square().mean(1)
                    + collision.amax(1).square()
                )
            )
        for _, grid2, low, high, T2 in environment:
            local = torch.einsum(
                "fji,nfvj->nfvi", T2[:, :3, :3], world - T2[None, :, :3, 3][:, :, None]
            ).reshape(N, -1, 3)
            xyz = 2 * (local - low) / (high - low) - 1
            clip = xyz.clamp(-1, 1)
            sd = F.grid_sample(
                grid2.expand(N, -1, -1, -1, -1),
                clip[:, :, None, None],
                align_corners=True,
                padding_mode="border",
            ).reshape(N, -1)
            sd += torch.linalg.vector_norm((xyz - clip) * (high - low) / 2, dim=-1)
            collision = torch.relu(0.0003 - sd) * 1000
            loss += (
                10
                * constraint_scale
                * (
                    collision.topk(32, dim=1).values.square().mean(1)
                    + collision.amax(1).square()
                )
            )
        for j, ids in enumerate(skin.tip[:2]):
            dist = torch.linalg.vector_norm(
                (v[:, ids] - target[:, j, None]) * 1000, dim=-1
            )
            nearest = dist.topk(8, largest=False, dim=1)
            loss += torch.relu(nearest.values - patch_radius_mm).square().mean(1) * (
                3 * constraint_scale
            )
            surface_gap = torch.gather(d[:, ids], 1, nearest.indices)
            loss += torch.relu(surface_gap.abs() - 0.5).square().mean(1) * (
                3 * constraint_scale
            )
        # Wrist stays upstream of the demonstrated approach, with bounded residual.
        loss += (
            torch.relu(
                ((H[:, :3, 3] - tt(center)) * tt(approach)).sum(1) * 1000 + 20
            ).square()
            * 2
        )
        loss += q[:, 6:15].square().mean(1) * 0.1 + q[:, 3:6].square().mean(1) * 0.1
        if projected is not None:
            # Keep the learned finger arrangement while adapting actual Worker skin.
            loss += 10 * (q[:, 6:] - q_prior[:, 6:]).square().mean(1)
        if step % 4 == 0:
            tip = v[:, tipids]
            _, contact = calculate_contact_capsule(
                tip, torch.zeros_like(tip), points, normals
            )
            for sl in tip_parts:
                loss += (
                    1 - contact[:, sl, 0].topk(8, dim=1).values.mean(1)
                ).square() * 8
        loss.mean().backward()
        opt.step()
        with torch.no_grad():
            q[:, :3].clamp_(-6, 6)
            q[:, 3:6].clamp_(-0.9, 0.9)
            q[:, 15:] = torch.minimum(
                torch.clamp(q[:, 15:], min=0),
                tt(np.deg2rad(POLICY["four_finger_shared_max"])),
            )
            q[:, 6:15] = project_thumb(q[:, 6:15], hinge_axes)
        if step in [int(steps * 0.65), int(steps * 0.85)]:
            for g in opt.param_groups:
                g["lr"] *= 0.3
    v, H, gr, _ = forward()
    v = v.detach().cpu().numpy() * 1000
    H = H.detach().cpu().numpy()
    gr = gr.detach().cpu().numpy()
    results = []
    for i in range(N):
        d = sdf(v[i])
        gaps, human_anchors, region_offsets, surface_gaps = [], [], [], []
        for j, ids in enumerate(skin.tip[:2]):
            reference = np.asarray(target_seeds[i])[j] * 1000
            order = np.argsort(np.linalg.norm(v[i, ids] - reference, axis=1))[:8]
            pad = v[i, ids[order]]
            surface_gaps.append(float(abs(d[ids[order]]).mean()))
            anchor = pad.mean(0)
            for _ in range(4):
                gradient = np.array(
                    [
                        (
                            sdf((anchor + np.eye(3)[k] * 0.5)[None])[0]
                            - sdf((anchor - np.eye(3)[k] * 0.5)[None])[0]
                        )
                        for k in range(3)
                    ]
                )
                anchor -= (
                    sdf(anchor[None])[0]
                    * gradient
                    / max(float(gradient @ gradient), 1e-8)
                )
            gaps.append(float(np.linalg.norm(pad - anchor, axis=1).mean()))
            human_anchors.append((anchor * 0.001).tolist())
            region_offsets.append(float(np.linalg.norm(anchor - reference)))
        depth = max(0, -float(d.min()))
        cross = sum(
            hits(v[i, a], v[i, b])
            for j, a in enumerate(skin.faces)
            for b in skin.faces[j + 1 :]
        )
        env_depth = 0.0
        world = (
            np.einsum("fij,vj->fvi", field["T"][frames, :3, :3], v[i] * 0.001)
            + field["T"][frames, :3, 3][:, None]
        )
        for support in supports:
            low, high = np.asarray(support["bounds"])
            box = np.abs(world - (low + high) / 2) - (high - low) / 2
            sd = np.linalg.norm(box.clip(0), axis=-1) + box.max(-1).clip(max=0)
            env_depth = max(env_depth, -float(sd.min()) * 1000)
        for path, *_ in environment:
            T2, sd2 = field_data(path)
            local = np.einsum(
                "fji,fvj->fvi", T2[frames, :3, :3], world - T2[frames, :3, 3][:, None]
            )
            env_depth = max(env_depth, -float(sd2(local.reshape(-1, 3) * 1000).min()))
        results.append(
            dict(
                candidate=i,
                depth_mm=depth,
                environment_depth_mm=env_depth,
                gaps_mm=gaps,
                human_anchors_object_local_m=human_anchors,
                source_patch_radius_mm=patch_radius_mm,
                source_patch_offsets_mm=region_offsets,
                tip_surface_gap_mm=surface_gaps,
                finger_crossings=cross,
                score=max(gaps) + 2 * max(depth, env_depth) + 100 * min(cross, 1),
                passed=max(depth, env_depth) <= PROFILE["penetration_review_mm"]
                and max(gaps) <= PROFILE["static_patch_gap_mm"]
                and cross == 0
                and max(region_offsets) <= patch_radius_mm + 3
                and max(surface_gaps) <= PROFILE["static_tip_surface_gap_mm"],
            )
        )
    best = min(results, key=lambda r: (not r["passed"], r["score"]))
    i = best["candidate"]
    return (
        H[i],
        gr[i],
        dict(
            selected=best,
            visual_policy=PROFILE,
            candidates=results,
            official_contactopt_kernel_calls=(steps + 3) // 4,
            joint_policy_sha256=POLICY_SHA256,
            thumb_hinge_axes=hinge_axes.tolist(),
            four_finger_dofs=3,
            thumb_dofs=5,
            thumb_serialized_rotvec_components=9,
            native_finger_core_repulsion=True,
            constraint_scale=constraint_scale,
            optimizer_parameters=q.detach().cpu().tolist(),
            finger_core_radii_m=self_collision.radii.detach().cpu().tolist(),
            donor_grasp_used=False,
            grasp_prior=(
                "official_GrabNet" if projected is not None else "geometric_multistart"
            ),
            prior_projection=(
                None
                if projected is None
                else {
                    k: v
                    for k, v in projected.items()
                    if k
                    in ("source_candidate_ids", "bone_direction_rmse", "seed_kinds")
                }
            ),
            device=device,
        ),
        H,
        gr,
    )


def solve(rig, skin, side, event, steps=800, context=None, prior=None):
    """One bounded retry policy for any failed static fit, without looser gates."""
    attempts = []
    best = None
    calls = 0
    for budget, scale in ((steps, 1.0), (steps * 2, 10.0)):
        candidate = _solve_once(
            rig,
            skin,
            side,
            event,
            budget,
            context,
            prior,
            constraint_scale=scale,
            warm_start=None if best is None else best[2]["optimizer_parameters"],
        )
        qa = candidate[2]
        calls += qa["official_contactopt_kernel_calls"]
        attempts.append(
            dict(steps=budget, constraint_scale=scale, selected=qa["selected"])
        )
        rank = lambda c: (not c[2]["selected"]["passed"], c[2]["selected"]["score"])
        if best is None or rank(candidate) < rank(best):
            best = candidate
        if qa["selected"]["passed"]:
            break
    best[2]["automatic_attempts"] = attempts
    best[2]["official_contactopt_kernel_calls"] = calls
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--contacts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--support-cache", type=Path)
    p.add_argument("--grabnet-priors", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    rig = np.load(a.run / "human41/output/worker-mocap-prior.npz")
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    provenance = dict(
        solver_sha256=sha(__file__),
        contactopt_kernel_sha256=sha(Path(__file__).with_name("contactopt_kernel.py")),
        rig_sha256=sha(a.run / "human41/output/worker-mocap-prior.npz"),
        skin_sha256={
            s: sha(a.run / "a1-slender-grip" / ("skin-" + s + ".npz")) for s in "LR"
        },
        torch_version=torch.__version__,
        numpy_version=np.__version__,
    )
    skins = {
        s: Skin(a.run / "a1-slender-grip" / ("skin-" + s + ".npz"), rig, s)
        for s in "LR"
    }
    for path in sorted(a.contacts.glob("*/contacts.json")):
        report = json.loads(path.read_text())
        folder = a.output / path.parent.name
        folder.mkdir()
        context = None
        if a.support_cache and report.get("events"):
            support_path = a.support_cache / path.parent.name / "supports.json"
            if not support_path.exists():
                (folder / "failure.json").write_text(
                    json.dumps(dict(error="Missing source support geometry"))
                )
                continue
            support_info = json.loads(support_path.read_text())
            if support_info["source_contacts_sha256"] != sha(path):
                raise RuntimeError("Support input provenance mismatch")
            context = dict(
                supports=support_info["supports"], fields=report["job"]["fields"]
            )
        for i, event in enumerate(report.get("events", [])):
            t = time.monotonic()
            try:
                prior = None
                prior_meta = None
                if a.grabnet_priors:
                    prior_path = (
                        a.grabnet_priors / path.parent.name / f"prior-{i:02d}.npz"
                    )
                    prior_meta = json.loads(prior_path.with_suffix(".json").read_text())
                    if prior_meta["source_contacts_sha256"] != sha(path) or prior_meta[
                        "field_sha256"
                    ] != sha(event["field"]):
                        raise ValueError("GrabNet prior source mismatch")
                    if prior_meta["output_sha256"] != sha(prior_path):
                        raise ValueError("GrabNet candidate integrity mismatch")
                    prior = np.load(prior_path)
                H, grip, qa, all_H, all_grip = solve(
                    rig,
                    skins[event["side"]],
                    event["side"],
                    event,
                    context=context,
                    prior=prior,
                )
                np.savez_compressed(
                    folder / f"grasp-{i:02d}.npz",
                    object_from_hand=H,
                    grip=grip,
                    candidate_object_from_hand=all_H,
                    candidate_grip=all_grip,
                )
                (folder / f"grasp-{i:02d}.json").write_text(
                    json.dumps(
                        dict(
                            event=event,
                            qa=qa,
                            seconds=time.monotonic() - t,
                            source_contacts_sha256=sha(path),
                            field_sha256=sha(event["field"]),
                            provenance=provenance,
                            grabnet_provenance=prior_meta,
                        ),
                        indent=2,
                    )
                )
                print(
                    path.parent.name,
                    i,
                    event["side"],
                    event["object"],
                    qa["selected"],
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
            except Exception as exc:
                (folder / f"grasp-{i:02d}-failure.json").write_text(
                    json.dumps(dict(error=repr(exc)), indent=2)
                )
                print(path.parent.name, i, "FAILED", repr(exc), flush=True)


if __name__ == "__main__":
    main()
