"""Robot-reference-driven native Worker trajectories with official Mink IK.

Inputs are geometry-derived contacts and native hand fits; no old human episode
motion is loaded. One avatar model, one joint policy, one algorithm for all jobs.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import mink, mujoco
from geometry import fk, Skin, field_data
from worker_model import (
    build_model,
    tasks_for,
    set_targets,
    broad_limits,
    native_pose,
    distribute_forearm_roll,
    ease,
)
from wrist_limit import native_angles, PALM_BEND_DEGREES, PalmBendLimit
from closure import (
    plan as plan_closure,
    sample as sample_closure,
    pregrasp,
    approach_amount,
)

from joint_policy import POLICY, POLICY_SHA256

RULE = dict(
    joint_policy_sha256=POLICY_SHA256,
    clavicle_degrees=POLICY["clavicle_protraction"],
    shoulder_degrees=POLICY["shoulder_semantic_hinges"],
    elbow_degrees=POLICY["active_elbow_geometric"],
    forearm_degrees=POLICY["forearm_roll"],
    wrist_degrees=[POLICY["wrist_flex"], POLICY["wrist_dev"]],
    palm_forearm_bend_degrees=PALM_BEND_DEGREES,
    joint_velocity_degrees_s=POLICY["joint_velocity_degrees_s"],
    contact_cost=500,
    wrist_position_cost=30,
    wrist_orientation_cost=5,
    posture_cost=0.01,
    minimum_clearance_m=0.003,
    qp_solver="daqp",
)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pose_lerp(A, B, a):
    H = A.copy()
    H[:3, 3] = (1 - a) * A[:3, 3] + a * B[:3, 3]
    H[:3, :3] = (
        A[:3, :3]
        @ Rotation.from_rotvec(
            Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec() * a
        ).as_matrix()
    )
    return H


def prepare(rig, record, grasps, refs, z, contacts_path):
    rest = rig["rest"]
    parents = rig["parents"]
    names = [x.split("/")[-1] for x in rig["names"]]
    ix = names.index
    n = len(z["frame_index"])
    camera = z["camera2env_head"]
    forward = camera[0, :3, :3] @ np.array([0.0, 0.0, -1.0])
    forward[2] = 0
    forward /= np.linalg.norm(forward)
    yaw = np.arctan2(forward[1], forward[0]) - np.pi / 2
    W = np.eye(4)
    W[:3, :3] = Rotation.from_euler("z", yaw).as_matrix() @ np.diag([-1.0, -1.0, 1.0])
    base = rest.copy()
    G = fk(base[None], parents, W)[0]
    for s in "LR":
        u, e = [ix(s + "_" + x) for x in ["Upperarm", "Forearm"]]
        direction = G[e, :3, 3] - G[u, :3, 3]
        direction /= np.linalg.norm(direction)
        turn = Rotation.align_vectors(np.array([[0.0, 0.0, -1.0]]), direction[None])[
            0
        ].as_matrix()
        base[u, :3, :3] = G[parents[u], :3, :3].T @ turn @ G[u, :3, :3]
    G = fk(base[None], parents, W)[0]
    events = []
    for i, event in enumerate(record["events"]):
        f = grasps / f"grasp-{i:02d}.npz"
        m = grasps / f"grasp-{i:02d}.json"
        if not f.exists():
            raise RuntimeError("Missing automatic hand fit")
        result = json.loads(m.read_text())
        if result["source_contacts_sha256"] != sha(contacts_path):
            raise RuntimeError("Contact provenance mismatch")
        if result.get("field_sha256") and result["field_sha256"] != sha(event["field"]):
            raise RuntimeError("Object surface changed since fitting")
        if not result["qa"]["selected"]["passed"]:
            raise RuntimeError("Static hand fit failed")
        fit = np.load(f)
        T = np.load(event["field"])["T"]
        H = fit["object_from_hand"]
        goals = T @ H
        events.append(
            dict(
                **event,
                H=H,
                grip=fit["grip"],
                goals=goals,
                pads=(np.array(event["anchors_object_local_m"]) - H[:3, 3]) @ H[:3, :3],
                objectT=T,
                grasp_prior=result["qa"].get("grasp_prior", "geometric_multistart"),
                grabnet_provenance=result.get("grabnet_provenance"),
                candidates=(
                    [
                        dict(
                            H=fit["candidate_object_from_hand"][r["candidate"]],
                            grip=fit["candidate_grip"][r["candidate"]],
                            anchors=np.asarray(
                                r.get(
                                    "human_anchors_object_local_m",
                                    event["anchors_object_local_m"],
                                )
                            ),
                            id=r["candidate"],
                        )
                        for r in sorted(
                            result["qa"]["candidates"], key=lambda r: r["score"]
                        )
                        if r["passed"]
                    ][:8]
                    if "candidate_object_from_hand" in fit
                    else [
                        dict(
                            H=H,
                            grip=fit["grip"],
                            anchors=np.asarray(event["anchors_object_local_m"]),
                            id=result["qa"]["selected"]["candidate"],
                        )
                    ]
                ),
            )
        )
    points = np.concatenate(
        [e["goals"][e["contact_start"] : e["end_exclusive"], :3, 3] for e in events]
    )
    mid = np.median(points, axis=0)
    # Center each contact workspace on its corresponding shoulder, not on the
    # sternum. This also handles single-arm clips without inducing cross-body
    # reaches solely because only one side contributed to the centroid.
    shoulder_roots = np.concatenate(
        [
            e["goals"][e["contact_start"] : e["end_exclusive"], :3, 3]
            - G[ix(e["side"] + "_Upperarm"), :3, 3]
            for e in events
        ]
    )
    root_center = np.median(shoulder_roots, axis=0) - forward * 0.3
    shoulder_z = mid[2] + 0.25
    W[:3, 3] = np.array(
        [
            root_center[0],
            root_center[1],
            shoulder_z - (G[ix("L_Upperarm"), 2, 3] + G[ix("R_Upperarm"), 2, 3]) / 2,
        ]
    )
    return base, W, events, forward


def setup_side(rig, base, W, events, scene, side):
    names = [x.split("/")[-1] for x in rig["names"]]
    model, q0, xml, joints = build_model(
        rig["rest"],
        base,
        rig["parents"],
        names,
        W,
        events[0]["pads"],
        scene,
        RULE,
        side,
    )
    cfg = mink.Configuration(model, q=q0)
    pt, wt, post = tasks_for(model, RULE, q0)
    return model, q0, xml, joints, cfg, pt, wt, post


def stand_outside_support(world, base, parents, names, forward, supports):
    """Keep an upright torso behind the source work surface, without task offsets."""
    world = world.copy()
    direction = -forward[:2]
    for _ in range(len(supports) + 1):
        changed = False
        for support in supports:
            chest3 = fk(base[None], parents, world)[0, names.index("Spine02"), :3, 3]
            bounds = np.asarray(support["bounds"])
            # Match the torso capsule used by the actual arm model. A 2-D
            # footprint test incorrectly forbids an upright torso that is
            # entirely above a low support (legs are not constrained here).
            if chest3[2] - 0.24 - 0.105 > bounds[1, 2] + 0.003:
                continue
            if chest3[2] - 0.02 + 0.105 < bounds[0, 2] - 0.003:
                continue
            chest = chest3[:2]
            lo, hi = bounds[:, :2]
            lo, hi = lo - 0.14, hi + 0.14
            if np.all(chest >= lo) and np.all(chest <= hi):
                distances = [
                    (
                        (hi[k] - chest[k]) / direction[k]
                        if direction[k] > 0
                        else (lo[k] - chest[k]) / direction[k]
                    )
                    for k in range(2)
                    if abs(direction[k]) > 1e-8
                ]
                world[:2, 3] += direction * (min(distances) + 0.005)
                changed = True
        if not changed:
            return world
    raise RuntimeError("No upright placement outside source support surfaces")


def run(jobdir, grasps, rig, out, support_cache=None, run_root=None, candidate_rank=0):
    started = time.monotonic()
    record = json.loads((jobdir / "contacts.json").read_text())
    if not record.get("events"):
        raise RuntimeError("No supported contact events; no motion generated")
    job = record["job"]
    z = np.load(job["trajectory"])
    refs = np.load(jobdir / "robot-reference.npz")
    support_path = None
    if support_cache:
        support_path = support_cache / job["id"] / "supports.json"
        support_info = json.loads(support_path.read_text())
        assert support_info["source_contacts_sha256"] == sha(jobdir / "contacts.json")
        assert (
            support_info["source_replay_sha256"] == record["source_robot_replay_sha256"]
        )
        record["supports"] = support_info["supports"]
    n = len(z["frame_index"])
    times = z["published_timestamp_s"]
    dt = float(np.median(np.diff(times)))
    names = [x.split("/")[-1] for x in rig["names"]]
    ix = names.index
    parents = rig["parents"]
    rest = rig["rest"]
    base, W, events, forward = prepare(
        rig, record, grasps, refs, z, jobdir / "contacts.json"
    )
    if not record.get("supports"):
        raise RuntimeError(
            "No source support collider; do not silently ignore the scene"
        )
    support = max(record["supports"], key=lambda s: s["bounds"][1][2])["bounds"]
    scene = dict(
        support_bounds=support, head_camera_position=z["camera2env_head"][0, :3, 3]
    )
    # Shared finite candidate search for the entire clip, never per-frame body drift.
    trials = []
    best = None
    ranked_solutions = []
    # Geometry-derived search has no task/episode lookup. Deduplicate projected
    # placements: several forward offsets can collapse onto the same table edge.
    lateral = np.cross([0.0, 0.0, 1.0], forward)
    visited = set()
    for advance, side_offset in [
        (0.0, 0.0),
        (-0.1, 0.0),
        (0.1, 0.0),
        (0.0, -0.12),
        (0.0, 0.12),
    ]:
        for height in [-0.05, 0.05, 0.15, 0.25]:
            world = W.copy()
            world[:3, 3] += forward * advance + lateral * side_offset + [0, 0, height]
            world = stand_outside_support(
                world, base, parents, names, forward, record["supports"]
            )
            placement = tuple(np.round(world[:3, 3], 6))
            if placement in visited:
                continue
            visited.add(placement)
            worst = 0.0
            total = 0.0
            ok = True
            choices = []
            for side in "LR":
                ee = [e for e in events if e["side"] == side]
                if not ee:
                    continue
                model, q0, xml, joints, cfg, pt, wt, post = setup_side(
                    rig, base, world, ee, scene, side
                )
                limits = broad_limits(model, RULE)
                try:
                    for event in ee:
                        winner = None
                        for candidate in event["candidates"]:
                            try:
                                H = candidate["H"]
                                pads = (candidate["anchors"] - H[:3, 3]) @ H[:3, :3]
                                cfg.update(q0)
                                errors = []
                                seed_errors = []
                                wrist_strain = []
                                collision = 0.0
                                for f in np.unique(
                                    np.linspace(
                                        event["contact_start"],
                                        event["end_exclusive"] - 1,
                                        5,
                                    ).astype(int)
                                ):
                                    goal = event["objectT"][f] @ H
                                    for i, pad in enumerate(pads):
                                        model.site_pos[
                                            model.site("pad" + str(i)).id
                                        ] = pad
                                    cfg.data.mocap_pos[0] = z["camera2env_head"][
                                        f, :3, 3
                                    ]
                                    mujoco.mj_forward(model, cfg.data)
                                    set_targets(pt, wt, goal, pads)
                                    for _ in range(90):
                                        v = mink.solve_ik(
                                            cfg,
                                            [*pt, wt, post],
                                            0.02,
                                            "daqp",
                                            limits=limits,
                                            damping=1e-4,
                                        )
                                        cfg.integrate_inplace(v, 0.02)
                                    actual = cfg.get_transform_frame_to_world(
                                        "hand", "body"
                                    ).as_matrix()
                                    pad_error = float(
                                        np.linalg.norm(
                                            (actual[:3, :3] @ pads.T).T
                                            + actual[:3, 3]
                                            - ((goal[:3, :3] @ pads.T).T + goal[:3, 3]),
                                            axis=1,
                                        ).max()
                                    )
                                    errors.append(pad_error)
                                    wrist_strain.append(
                                        float(np.linalg.norm(cfg.q[-2:]))
                                    )
                                    seed_errors.append(
                                        max(
                                            0.05
                                            * np.linalg.norm(
                                                Rotation.from_matrix(
                                                    actual[:3, :3].T @ goal[:3, :3]
                                                ).as_rotvec()
                                            ),
                                            float(
                                                np.linalg.norm(
                                                    actual[:3, 3] - goal[:3, 3]
                                                )
                                            ),
                                        )
                                    )
                                    collision = max(
                                        collision,
                                        -min(
                                            mujoco.mj_geomDistance(
                                                model, cfg.data, a, b, 1.0, None
                                            )
                                            for a, b in limits[1].geom_id_pairs
                                        ),
                                    )
                                cost = (
                                    max(errors)
                                    + np.mean(errors) * 0.1
                                    + collision * 10
                                    + max(seed_errors)
                                    + 0.02 * max(wrist_strain) ** 2
                                )
                                if winner is None or cost < winner[0]:
                                    winner = (
                                        cost,
                                        candidate,
                                        pads,
                                        max(max(errors), max(seed_errors)),
                                    )
                            except mink.NoSolutionFound:
                                continue
                        if winner is None:
                            raise RuntimeError(
                                "All grasp candidates infeasible at this stance"
                            )
                        worst = max(worst, winner[3])
                        total += winner[0]
                        choices.append((event, winner[1], winner[2]))
                except Exception:
                    ok = False
                    break
            trials.append(
                dict(
                    advance=advance,
                    lateral=side_offset,
                    height=height,
                    root_translation_m=world[:3, 3].tolist(),
                    worst_contact_error_m=worst,
                    qp_completed=ok,
                )
            )
            score = (
                worst
                + total * 0.01
                + (abs(advance) + abs(side_offset) + abs(height)) * 0.005
            )
            if ok:
                ranked_solutions.append((score, world, choices))
    ranked_solutions.sort(key=lambda item: item[0])
    if not 0 <= candidate_rank < len(ranked_solutions):
        raise RuntimeError("No more feasible common stance candidates")
    best = ranked_solutions[candidate_rank]
    W = best[1]
    for event, candidate, pads in best[2]:
        event.update(
            H=candidate["H"],
            grip=candidate["grip"],
            pads=pads,
            goals=event["objectT"] @ candidate["H"],
            selected_candidate=candidate["id"],
            human_anchors_object_local_m=candidate["anchors"].tolist(),
        )
    closure_reports = []
    for i, event in enumerate(events):
        skin = Skin(
            run_root / "a1-slender-grip" / ("skin-" + event["side"] + ".npz"),
            rig,
            event["side"],
        )
        curve, qa = plan_closure(rig, skin, event["side"], event["grip"])
        event["closure"] = curve
        event["pregrasp"] = pregrasp(rig, skin, event["side"], curve)
        qa["pregrasp"] = event["pregrasp"]
        np.savez_compressed(out / f"closure-{i:02d}.npz", rotations=curve)
        closure_reports.append(qa)
    sequence = np.repeat(base[None], n, 0)
    reports = {}
    params = {}
    pose_seeds = {}
    initialization_recovery = []
    for side in "LR":
        ee = sorted(
            [e for e in events if e["side"] == side], key=lambda e: e["contact_start"]
        )
        if not ee:
            continue
        model, q0, xml, joints, cfg, pt, wt, post = setup_side(
            rig, base, W, ee, scene, side
        )
        limits = broad_limits(model, RULE)
        frame_limit = mink.ConfigurationLimit(model)
        limits.append(frame_limit)
        # Robot contact regions stay fixed; its high home pose is not a human rest pose.
        from phase_targets import targets as phase_targets, neutral_transitions

        goals = phase_targets(refs[side], [dict(e, T=e["objectT"]) for e in ee])
        neutral = cfg.get_transform_frame_to_world("hand", "body").as_matrix()
        goals = neutral_transitions(
            goals, neutral, ee, times, support_top=support[1][2]
        )
        handj = [
            ix(side + "_" + d + str(j))
            for d in ["Thumb", "Index", "Mid", "Ring", "Pinky"]
            for j in [1, 2, 3]
        ]
        fingers = np.repeat(rest[handj, :3, :3][None], n, 0)
        pads_for = np.repeat(ee[0]["pads"][None], n, 0)
        active = np.zeros(n, bool)
        previous_end = 0
        for event_index, event in enumerate(ee):
            b, e = event["contact_start"], event["end_exclusive"]
            lead = max(previous_end, b - round(2.0 / dt))
            tail = min(n, e + round(0.8 / dt))
            offset = np.linalg.inv(refs[side][b]) @ event["goals"][b]
            for f in range(lead, tail):
                if f < b:
                    close = approach_amount(
                        f,
                        lead,
                        b,
                        max(lead, b - round(0.5 / dt)),
                        event["pregrasp"]["fraction"],
                    )
                elif f < e:
                    goals[f] = event["goals"][f]
                    close = 1.0
                    active[f] = True
                else:
                    a = ease((f - e) / max(1, tail - e))
                    close = 1 - a
                fingers[f] = sample_closure(event["closure"], close)
                pads_for[f] = event["pads"]
            previous_end = e
        chain = [
            int(parents[ix(side + "_Upperarm")]),
            ix(side + "_Upperarm"),
            ix(side + "_Forearm"),
            ix(side + "_Hand"),
        ]
        # Contact-anchored bidirectional warm start prevents a poor initial IK
        # branch from propagating through the whole episode. The final pass
        # still enforces source-time velocity limits.
        anchor = ee[0]["contact_start"]
        reference = np.empty((n, model.nq))

        def fit_frame(f, iterations):
            cfg.data.mocap_pos[0] = z["camera2env_head"][f, :3, 3]
            for i, pad in enumerate(pads_for[f]):
                model.site_pos[model.site("pad" + str(i)).id] = pad
            mujoco.mj_forward(model, cfg.data)
            set_targets(pt, wt, goals[f], pads_for[f])
            for _ in range(iterations):
                try:
                    v = mink.solve_ik(
                        cfg,
                        [*pt, wt, post],
                        0.02,
                        "daqp",
                        limits=limits[:-1],
                        damping=1e-4,
                    )
                except mink.NoSolutionFound:
                    # An infeasible collision-recovery linearization must not
                    # discard an entire episode before joint trajectory solving.
                    # This is a seed only: keep anatomical bounds and coupled
                    # palm limits, defer collision recovery to the whole-motion
                    # optimizer. No accepted output bypasses its full-skin gate.
                    v = mink.solve_ik(
                        cfg,
                        [*pt, wt, post],
                        0.02,
                        "daqp",
                        limits=[mink.ConfigurationLimit(model), PalmBendLimit(model)],
                        damping=1e-3,
                    )
                    if not any(
                        r.get("side") == side
                        and r.get("frame") == f
                        and r.get("stage") == "warm_start"
                        for r in initialization_recovery
                    ):
                        initialization_recovery.append(
                            dict(
                                side=side,
                                frame=f,
                                stage="warm_start",
                                reason="infeasible proxy recovery; bounded seed deferred to full-motion collision solve",
                                accepted_motion=False,
                            )
                        )
                cfg.integrate_inplace(v, 0.02)

        cfg.update(q0)
        fit_frame(anchor, 180)
        reference[anchor] = cfg.q.copy()
        for f in range(anchor - 1, -1, -1):
            fit_frame(f, 18)
            reference[f] = cfg.q.copy()
        cfg.update(reference[anchor])
        for f in range(anchor + 1, n):
            fit_frame(f, 18)
            reference[f] = cfg.q.copy()
        pose_seeds[side] = reference.copy()
        cfg.update(reference[0])
        qs = []
        err = []
        clear = []
        for f in range(n):
            cfg.data.mocap_pos[0] = z["camera2env_head"][f, :3, 3]
            for i, pad in enumerate(pads_for[f]):
                model.site_pos[model.site("pad" + str(i)).id] = pad
            mujoco.mj_forward(model, cfg.data)
            set_targets(pt, wt, goals[f], pads_for[f])
            prev = cfg.q.copy()
            frame_dt = float(times[f] - times[f - 1]) if f else dt
            step = np.deg2rad(RULE["joint_velocity_degrees_s"]) * frame_dt
            frame_limit.lower = np.maximum(model.jnt_range[:, 0], prev - step)
            frame_limit.upper = np.minimum(model.jnt_range[:, 1], prev + step)
            post.set_target(reference[f])
            try:
                for _ in range(12):
                    v = mink.solve_ik(
                        cfg, [*pt, wt, post], 0.02, "daqp", limits=limits, damping=1e-4
                    )
                    cfg.integrate_inplace(v, 0.02)
            except mink.NoSolutionFound:
                cfg.update(reference[f])
                initialization_recovery.append(
                    dict(
                        side=side,
                        frame=f,
                        reason="causal velocity/recovery conflict; bidirectional pose seed retained",
                        accepted_motion=False,
                    )
                )
            pose = native_pose(cfg, base, parents, names, W, side)
            sequence[f, chain, :3, :3] = pose[chain, :3, :3]
            sequence[f, handj, :3, :3] = fingers[f]
            distribute_forearm_roll(sequence[f], rest, parents, names, side, cfg.q[5])
            qs.append(cfg.q.copy())
            err.append(
                float(
                    np.linalg.norm(
                        cfg.get_transform_frame_to_world("hand", "body").translation()
                        - goals[f, :3, 3]
                    )
                )
            )
            clear.append(
                min(
                    mujoco.mj_geomDistance(model, cfg.data, a, b, 1.0, None)
                    for a, b in limits[1].geom_id_pairs
                )
            )
        qs = np.array(qs)
        params[side] = qs
        reports[side] = dict(
            hold_wrist_error_p95_mm=float(
                np.percentile(np.array(err)[active], 95) * 1000
            ),
            hold_wrist_error_max_mm=float(np.array(err)[active].max() * 1000),
            proxy_clearance_min_mm=float(min(clear) * 1000),
            joint_speed_peak_deg_s=float(
                abs(np.diff(qs, axis=0)).max() / dt * 180 / np.pi
            ),
            joint_limits_satisfied=bool(
                np.all(qs >= model.jnt_range[:, 0] - 1e-5)
                and np.all(qs <= model.jnt_range[:, 1] + 1e-5)
            ),
        )
        ET.ElementTree(xml).write(out / (side + "-model.xml"), encoding="unicode")
    np.savez_compressed(out / "pose-seed-parameters.npz", **pose_seeds)
    G = fk(sequence, parents, W)
    center = (
        G[0, ix("Spine02"), :3, 3]
        + np.median(np.concatenate([e["goals"][:, :3, 3] for e in events]), axis=0)
    ) / 2
    origin = center + forward * 1.8 + [0, 0, 0.6]
    zz = origin - center
    zz /= np.linalg.norm(zz)
    xx = np.cross([0, 0, 1], zz)
    xx /= np.linalg.norm(xx)
    front = np.eye(4)
    front[:3, :3] = np.stack([xx, np.cross(zz, xx), zz], 1)
    front[:3, 3] = origin
    np.savez_compressed(
        out / "worker.npz",
        local=sequence.astype("float32"),
        world_transform=W,
        source_frame=z["frame_index"],
        time=times,
        ego=z["camera2env_head"][0],
        front=front,
    )
    np.savez_compressed(out / "joint-parameters.npz", **params)
    official = np.load(job["official_camera"])
    camera = dict(official)
    for view in ["ego", "front"]:
        d = out / view
        d.mkdir()
        if view == "ego":
            np.savez_compressed(d / "extrinsics.npz", **camera)
        else:
            np.savez_compressed(
                d / "extrinsics.npz",
                T_world_from_camera_usd=np.repeat(front[None], n, 0),
                T_world_from_camera_cv=np.repeat(
                    (front @ np.diag([1, -1, -1, 1]))[None], n, 0
                ),
                K_fx_fy_cx_cy=np.tile([450, 450, 320, 180], (n, 1)),
                timestamp_s=times,
            )
        info = dict(
            key=job["id"],
            frames=n,
            worker=str(out / "worker.npz"),
            worker_sha256=sha(out / "worker.npz"),
            stage=job["render_scene"],
            layout=job["layout"],
            original=job["original"],
            robot=job["robot_video"],
            video=job["robot_video_info"],
            full_body=view == "front",
        )
        (d / "input.json").write_text(json.dumps(info, indent=2))
    result = dict(
        status="motion_candidate_not_approved",
        task=job["id"],
        rule=RULE,
        source_contacts_sha256=sha(jobdir / "contacts.json"),
        worker_sha256=sha(out / "worker.npz"),
        solver_sha256=sha(__file__),
        stance_candidates=trials,
        initialization_rank=candidate_rank,
        available_initializations=len(ranked_solutions),
        initialization_recovery=initialization_recovery,
        selected_grasps=[
            dict(
                side=e["side"],
                object=e["object"],
                candidate=e["selected_candidate"],
                grasp_prior=e["grasp_prior"],
                grabnet_provenance=e["grabnet_provenance"],
                human_anchors_object_local_m=e["human_anchors_object_local_m"],
            )
            for e in events
        ],
        arms=reports,
        seconds=time.monotonic() - started,
        notes="No human donor motion. Object poses and camera preserved. Full surface collision and video review still required.",
    )
    result["support_cache"] = str(support_path) if support_path else None
    result["closure_paths"] = closure_reports
    result["provenance"] = dict(
        rig_sha256=sha(run_root / "human41/output/worker-mocap-prior.npz"),
        arm_model_source_sha256=sha(Path(__file__).with_name("worker_model.py")),
        closure_source_sha256=sha(Path(__file__).with_name("closure.py")),
        official_camera_sha256=sha(job["official_camera"]),
        hand_fits_sha256={p.name: sha(p) for p in grasps.glob("grasp-*.npz")},
        hand_fit_reports_sha256={p.name: sha(p) for p in grasps.glob("grasp-*.json")},
        mujoco_version=mujoco.__version__,
        numpy_version=np.__version__,
    )
    (out / "config.json").write_text(json.dumps(result, indent=2))
    print(job["id"], reports, round(result["seconds"], 1), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--contacts", type=Path, required=True)
    p.add_argument("--grasps", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--support-cache", type=Path)
    a = p.parse_args()
    a.run = a.run.resolve()
    a.contacts = a.contacts.resolve()
    a.grasps = a.grasps.resolve()
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    rig = np.load(a.run / "human41/output/worker-mocap-prior.npz")
    for path in sorted(a.contacts.glob("*/contacts.json")):
        out = a.output / path.parent.name
        out.mkdir()
        try:
            run(
                path.parent,
                a.grasps / path.parent.name,
                rig,
                out,
                a.support_cache.resolve() if a.support_cache else None,
                a.run,
            )
        except Exception as exc:
            import traceback

            (out / "failure.json").write_text(
                json.dumps(
                    dict(error=repr(exc), traceback=traceback.format_exc()), indent=2
                )
            )
            print(path.parent.name, "FAILED", repr(exc), flush=True)


if __name__ == "__main__":
    main()
