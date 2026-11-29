"""Shared-root, simultaneous native-arm Mink refinement of generic candidates.

The source object motion and contact correspondence remain fixed. Root motion
is bounded and rate-limited; no task-specific waypoints or episode parameters.
"""

import argparse, copy, hashlib, json, shutil, time
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import numpy as np
import mink, mujoco
from collision_limit import RecoveringCollisionLimit
from geometry import fk, Skin
from hand_sdf_limit import HandSurfaceLimit
from worker_model import native_pose, ease, distribute_forearm_roll
from solve_motion import pose_lerp
from wrist_limit import PalmBendLimit
from motion_policy import ROOT_RANGE_M, ROOT_SPEED_M_S, NEUTRAL_SHOULDER_DEGREES


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(folder, sides):
    templates = {s: ET.parse(folder / (s + "-model.xml")).getroot() for s in sides}
    xml = ET.Element("mujoco", model="worker_shared_root")
    first = templates[sides[0]]
    for tag in ["compiler", "default"]:
        xml.append(copy.deepcopy(first.find(tag)))
    wb = ET.SubElement(xml, "worldbody")
    avatar = ET.SubElement(wb, "body", name="avatar")
    for name, axis in zip(["root_x", "root_y", "root_z"], ["1 0 0", "0 1 0", "0 0 1"]):
        ET.SubElement(
            avatar,
            "joint",
            name=name,
            type="slide",
            axis=axis,
            range=f"{-ROOT_RANGE_M} {ROOT_RANGE_M}",
        )
    ET.SubElement(avatar, "inertial", pos="0 0 0", mass="1", diaginertia=".01 .01 .01")
    for node in first.find("worldbody"):
        if node.get("name") == "torso":
            avatar.append(copy.deepcopy(node))
        elif node.get("name") in ["camera_guard_body", "belt"]:
            wb.append(copy.deepcopy(node))
    for side, template in templates.items():
        branch = copy.deepcopy(
            next(
                x for x in template.find("worldbody") if x.get("name") == "torso_frame"
            )
        )
        for node in branch.iter():
            if node.get("name"):
                node.set("name", side + "_" + node.get("name"))
        avatar.append(branch)
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    indices = {
        s: np.array(
            [
                model.joint(s + "_" + name).qposadr[0]
                for name in [
                    "clavicle_protraction",
                    "shoulder_0",
                    "shoulder_1",
                    "shoulder_2",
                    "elbow_flex",
                    "forearm_roll",
                    "wrist_flex",
                    "wrist_dev",
                ]
            ]
        )
        for s in sides
    }
    pairs = []
    for s in sides:
        pairs.extend(
            [
                ([s + "_forearm_geom", s + "_wrist_geom"], ["torso", "belt"]),
                (
                    [s + "_upper_arm", s + "_forearm_geom", s + "_wrist_geom"],
                    ["camera_guard"],
                ),
            ]
        )
    if len(sides) == 2:
        pairs.append(
            (["L_forearm_geom", "L_wrist_geom"], ["R_forearm_geom", "R_wrist_geom"])
        )
    pairs.append((["torso"], ["camera_guard", "belt"]))
    limits = [
        mink.ConfigurationLimit(model),
        RecoveringCollisionLimit(
            model,
            geom_pairs=pairs,
            minimum_distance_from_collisions=0.003,
            collision_detection_distance=0.07,
        ),
    ]
    limits.append(PalmBendLimit(model))
    return model, indices, limits, xml


def run(
    run_root, contacts, grasps, source, out, window_backend=False, hoi_upstream=None
):
    start = time.monotonic()
    config = json.loads((source / "config.json").read_text())
    record = json.loads((contacts / "contacts.json").read_text())
    rig = np.load(run_root / "human41/output/worker-mocap-prior.npz")
    z = np.load(record["job"]["trajectory"])
    raw = np.load(source / "worker.npz")
    local = raw["local"].copy()
    W = raw["world_transform"]
    n = len(local)
    times = raw["time"]
    dt = float(np.median(np.diff(times)))
    names = [x.split("/")[-1] for x in rig["names"]]
    parents = rig["parents"]
    refs = np.load(contacts / "robot-reference.npz")
    sides = sorted(config["arms"])
    model, indices, limits, xml = build(source, sides)
    seed_path = source / "pose-seed-parameters.npz"
    if not seed_path.exists():
        seed_path = source / "joint-parameters.npz"
    original_q = np.load(seed_path)
    q0 = np.zeros(model.nq)
    for s in sides:
        q0[indices[s]] = original_q[s][0]
    cfg = mink.Configuration(model, q=q0)
    source_G = fk(raw["local"], parents, W)
    samples = {}
    default_indices = {}
    hand_triangles = {}
    for side in "LR":
        skin = Skin(run_root / "a1-slender-grip" / ("skin-" + side + ".npz"), rig, side)
        # Keep all native skin vertices available to automatic collision witness
        # selection. The NLP still constrains a small fixed active set per frame.
        xyz = np.stack([skin.points(G) * 0.001 for G in source_G])
        coverage = np.unique(
            np.concatenate(
                [
                    np.linspace(0, len(skin.coef) - 1, 48).astype(int),
                    *[
                        ids[np.linspace(0, len(ids) - 1, min(10, len(ids))).astype(int)]
                        for ids in skin.tip
                    ],
                ]
            )
        )
        body_key = side + "_hand" if side in sides else "avatar"
        hand_triangles[body_key] = skin.triangles
        default_indices[body_key] = coverage[
            np.linspace(0, len(coverage) - 1, min(24, len(coverage))).astype(int)
        ]
        if side in sides:
            hand = source_G[:, names.index(side + "_Hand")]
            samples[side + "_hand"] = np.einsum(
                "nvi,nij->nvj", xyz - hand[:, None, :3, 3], hand[:, :3, :3]
            )
        else:
            samples["avatar"] = xyz
    support_info = (
        json.loads(Path(config["support_cache"]).read_text())
        if config.get("support_cache")
        else record
    )
    surface_limit = HandSurfaceLimit(
        model, samples, record["job"]["fields"], support_info["supports"]
    )
    surface_limit.default_indices = default_indices
    surface_limit.hand_triangles = hand_triangles
    surface_limit.support_meshes = [
        s["mesh"] for s in support_info["supports"] if s.get("mesh")
    ]
    limits.append(surface_limit)
    tasks = []
    targets = {}
    pads = {}
    active = {}
    closure_weight = {}
    for s in sides:
        ev = []
        for i, e in enumerate(record["events"]):
            if e["side"] != s:
                continue
            fit = np.load(grasps / f"grasp-{i:02d}.npz")
            H = fit["candidate_object_from_hand"][
                config["selected_grasps"][i]["candidate"]
            ]
            entry = dict(**e, H=H, T=np.load(e["field"])["T"])
            entry["anchors_object_local_m"] = config["selected_grasps"][i].get(
                "human_anchors_object_local_m", e["anchors_object_local_m"]
            )
            ev.append(entry)
        from phase_targets import targets as phase_targets, neutral_transitions

        goals = phase_targets(refs[s], ev)
        neutral_q = np.clip(
            np.zeros(model.nq),
            model.jnt_range[:, 0] + 1e-5,
            model.jnt_range[:, 1] - 1e-5,
        )
        for arm in sides:
            neutral_q[indices[arm][1:4]] = np.deg2rad(NEUTRAL_SHOULDER_DEGREES)
        neutral_cfg = mink.Configuration(model, q=neutral_q)
        neutral = neutral_cfg.get_transform_frame_to_world(
            s + "_hand", "body"
        ).as_matrix()
        goals = neutral_transitions(
            goals,
            neutral,
            ev,
            times,
            support_top=max(x[1, 2] for x in surface_limit.supports),
        )
        previous_end = 0
        ps = np.empty((n, 2, 3))
        mask = np.zeros(n, bool)
        for e in ev:
            b, end = e["contact_start"], e["end_exclusive"]
            pad = (np.asarray(e["anchors_object_local_m"]) - e["H"][:3, 3]) @ e["H"][
                :3, :3
            ]
            ps[previous_end:] = pad
            mask[b:end] = True
            previous_end = end
        targets[s], pads[s], active[s] = goals, ps, mask
        weight = np.zeros(n)
        for e in ev:
            b, end = e["contact_start"], e["end_exclusive"]
            for f in range(n):
                if f < b:
                    a = ease((times[f] - times[b] + 0.5) / 0.5)
                elif f < end:
                    a = 1.0
                else:
                    a = 1 - ease((times[f] - times[min(end, n - 1)]) / 0.8)
                weight[f] = max(weight[f], a)
        closure_weight[s] = weight
        for frame in ["wrist", "pad0", "pad1"]:
            t = mink.FrameTask(
                s + "_" + frame,
                "site",
                position_cost=(
                    config["rule"]["wrist_position_cost"]
                    if frame == "wrist"
                    else config["rule"]["contact_cost"]
                ),
                orientation_cost=(
                    config["rule"]["wrist_orientation_cost"] if frame == "wrist" else 0
                ),
            )
            tasks.append(t)
    root_cost = np.zeros(model.nv)
    root_cost[:3] = 50
    root_prior = mink.PostureTask(model, cost=root_cost)
    root_prior.set_target(q0)
    smooth = mink.PostureTask(model, cost=0.1)
    smooth.set_target(q0)
    temporal = mink.ConfigurationLimit(model)
    velocity = np.r_[np.full(3, ROOT_SPEED_M_S), np.full(model.nv - 3, np.deg2rad(120))]

    def set_frame(f):
        surface_limit.frame = f
        cfg.data.mocap_pos[0] = z["camera2env_head"][f, :3, 3]
        k = 0
        for s in sides:
            goal = targets[s][f]
            weight = closure_weight[s][f]
            tasks[k].set_position_cost(
                100 * (1 - weight) + config["rule"]["wrist_position_cost"] * weight
            )
            tasks[k].set_target(mink.SE3.from_matrix(goal))
            k += 1
            for j, pad in enumerate(pads[s][f]):
                model.site_pos[model.site(s + "_pad" + str(j)).id] = pad
                tasks[k].set_position_cost(config["rule"]["contact_cost"] * weight)
                tasks[k].set_target(
                    mink.SE3.from_translation(goal[:3, :3] @ pad + goal[:3, 3])
                )
                k += 1
        mujoco.mj_forward(model, cfg.data)

    window_q = None
    window_reports = []
    if window_backend or hoi_upstream:
        initial = np.zeros((n, model.nq))
        for s in sides:
            initial[:, indices[s]] = original_q[s]
        if hoi_upstream:
            from hoi_backend import solve

            window_q, window_reports = solve(
                hoi_upstream,
                model,
                xml,
                initial,
                times,
                targets,
                surface_limit,
                out,
                body_collision_limit=limits[1],
                contact_pads=pads,
                contact_active=active,
                closure_weight=closure_weight,
                task_costs=config["rule"],
            )
        else:
            from trajectory_qp import solve

            window_q, window_reports = solve(
                cfg, [*tasks, root_prior], limits, set_frame, initial, times, velocity
            )
    else:
        set_frame(0)
        for _ in range(180):
            v = mink.solve_ik(
                cfg,
                [*tasks, root_prior, smooth],
                0.02,
                "daqp",
                limits=limits,
                damping=1e-3,
            )
            cfg.integrate_inplace(v, 0.02)
    qs = []
    errors = {s: [] for s in sides}
    clear = []
    previous_velocity = np.zeros(model.nv)
    for f in range(n):
        set_frame(f)
        previous = cfg.q.copy()
        step = velocity * (float(times[f] - times[f - 1]) if f else dt)
        temporal.lower = np.maximum(model.jnt_range[:, 0], previous - step)
        temporal.upper = np.minimum(model.jnt_range[:, 1], previous + step)
        # A shared root acceleration envelope avoids frame-wise body jumps.
        for axis in range(3):
            temporal.lower[axis] = max(
                temporal.lower[axis],
                previous[axis] + previous_velocity[axis] * dt - 0.8 * dt * dt,
            )
            temporal.upper[axis] = min(
                temporal.upper[axis],
                previous[axis] + previous_velocity[axis] * dt + 0.8 * dt * dt,
            )
        smooth.set_target(previous + previous_velocity * dt * 0.5)
        if window_q is not None:
            cfg.update(window_q[f])
            set_frame(f)
        else:
            for _ in range(16):
                v = mink.solve_ik(
                    cfg,
                    [*tasks, root_prior, smooth],
                    0.02,
                    "daqp",
                    limits=[*limits, temporal],
                    damping=1e-3,
                )
                cfg.integrate_inplace(v, 0.02)
        previous_velocity = (cfg.q - previous) / dt
        qs.append(cfg.q.copy())
        shift = cfg.q[:3]
        effective = W.copy()
        effective[:3, 3] += shift
        pose = local[f].copy()
        for s in sides:
            proxy = SimpleNamespace(
                get_transform_frame_to_world=lambda name, kind, s=s: cfg.get_transform_frame_to_world(
                    s + "_" + name, kind
                )
            )
            solved = native_pose(proxy, pose, parents, names, effective, s)
            chain = [
                int(parents[names.index(s + "_Upperarm")]),
                names.index(s + "_Upperarm"),
                names.index(s + "_Forearm"),
                names.index(s + "_Hand"),
            ]
            pose[chain, :3, :3] = solved[chain, :3, :3]
            distribute_forearm_roll(
                pose, rig["rest"], parents, names, s, cfg.q[indices[s][5]]
            )
            errors[s].append(
                float(
                    np.linalg.norm(
                        cfg.get_transform_frame_to_world(
                            s + "_hand", "body"
                        ).translation()
                        - targets[s][f, :3, 3]
                    )
                )
            )
        root = int(np.flatnonzero(parents < 0)[0])
        pose[root, :3, 3] += W[:3, :3].T @ shift
        local[f] = pose
        clear.append(
            min(
                mujoco.mj_geomDistance(model, cfg.data, a, b, 1.0, None)
                for a, b in limits[1].geom_id_pairs
            )
        )
    qs = np.array(qs)
    data = dict(raw)
    data["local"] = local
    np.savez_compressed(out / "worker.npz", **data)
    np.savez_compressed(out / "whole-body-q.npz", q=qs)
    ET.ElementTree(xml).write(out / "whole-body-model.xml", encoding="unicode")
    for view in ["ego", "front"]:
        shutil.copytree(
            source / view,
            out / view,
            ignore=shutil.ignore_patterns(
                "diagnostic", "*.mp4", "render.json", "*.png"
            ),
        )
        path = out / view / "input.json"
        info = json.loads(path.read_text())
        info["worker"] = str(out / "worker.npz")
        info["worker_sha256"] = sha(out / "worker.npz")
        path.write_text(json.dumps(info, indent=2))
    config.update(
        worker_sha256=sha(out / "worker.npz"),
        whole_body=True,
        shared_root_speed_peak_m_s=float(
            np.linalg.norm(np.diff(qs[:, :3], axis=0) / dt, axis=1).max()
        ),
        shared_root_extent_m=np.ptp(qs[:, :3], axis=0).tolist(),
        shared_root_velocity_limit_m_s_per_axis=float(velocity[0]),
        whole_body_solver_sha256=sha(__file__),
        initialization_source=seed_path.name,
        native_hand_surface_constraints=True,
        trajectory_backend=(
            "official_hoi_retarget_with_worker_constraints" if hoi_upstream else "mink"
        ),
        seconds=time.monotonic() - start,
    )
    config["window_sqp"] = window_reports
    for s in sides:
        e = np.asarray(errors[s])[active[s]]
        q = qs[:, indices[s]]
        config["arms"][s] = dict(
            hold_wrist_error_p95_mm=float(np.percentile(e, 95) * 1000),
            hold_wrist_error_max_mm=float(e.max() * 1000),
            proxy_clearance_min_mm=float(min(clear) * 1000),
            joint_limits_satisfied=bool(
                np.all(q >= model.jnt_range[indices[s], 0] - 1e-5)
                and np.all(q <= model.jnt_range[indices[s], 1] + 1e-5)
            ),
            joint_speed_peak_deg_s=float(
                np.abs(np.diff(q, axis=0)).max() / dt * 180 / np.pi
            ),
        )
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(
        source.name,
        config["arms"],
        "root extent",
        config["shared_root_extent_m"],
        flush=True,
    )


def run_job(args):
    import contextlib
    import traceback
    from solve_motion import run as prepare_motion
    from verify_motion import verify

    run_root, contacts, grasps, source, folder, window, upstream = args
    folder.mkdir()
    attempts = folder / "attempts"
    attempts.mkdir()
    records, complete = [], []
    with (folder / "solver.log").open(
        "w", buffering=1
    ) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        for rank in range(3):
            trial = attempts / f"{rank:02d}"
            trial.mkdir()
            seed = source
            try:
                if rank:
                    seed = attempts / f"initialization-{rank:02d}"
                    seed.mkdir()
                    original = json.loads((source / "config.json").read_text())
                    support = (
                        Path(original["support_cache"]).parents[1]
                        if original.get("support_cache")
                        else None
                    )
                    rig = np.load(run_root / "human41/output/worker-mocap-prior.npz")
                    prepare_motion(
                        contacts,
                        grasps,
                        rig,
                        seed,
                        support_cache=support,
                        run_root=run_root,
                        candidate_rank=rank,
                    )
                print("COMMON_INITIALIZATION_ATTEMPT", rank, flush=True)
                run(run_root, contacts, grasps, seed, trial, window, upstream)
                verify(run_root, contacts, trial)
                qa = json.loads((trial / "verification.json").read_text())
                records.append(
                    dict(
                        rank=rank,
                        status=qa["status"],
                        directory=str(trial),
                        source=str(seed),
                    )
                )
                complete.append(
                    (
                        len(qa.get("failed_rows", [])),
                        qa.get("max_object_depth_mm", 1e9),
                        trial,
                    )
                )
                if qa["status"] == "geometry_pass_visual_pending":
                    break
            except Exception as exc:
                failure = dict(error=repr(exc), traceback=traceback.format_exc())
                (trial / "failure.json").write_text(json.dumps(failure, indent=2))
                records.append(
                    dict(
                        rank=rank,
                        status="solve_failed",
                        directory=str(trial),
                        error=repr(exc),
                        source=str(seed),
                    )
                )
                if "No more feasible common stance" in str(exc):
                    break
            finally:
                (folder / "attempts.json").write_text(json.dumps(records, indent=2))
        if complete:
            passed = [
                r for r in records if r["status"] == "geometry_pass_visual_pending"
            ]
            chosen = (
                Path(passed[0]["directory"])
                if passed
                else min(complete, key=lambda row: row[:2])[2]
            )
            # Promote aliases only inside this fresh experiment. Every attempted
            # initialization and its source/config remain available for audit.
            for child in chosen.iterdir():
                (folder / child.name).symlink_to(
                    child, target_is_directory=child.is_dir()
                )
            return (
                source.name,
                json.loads((chosen / "verification.json").read_text())["status"],
            )
        (folder / "failure.json").write_text(
            json.dumps(
                dict(error="All common initializations failed", attempts=records),
                indent=2,
            )
        )
        return source.name, "FAILED all common initializations"


def main():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    p = argparse.ArgumentParser()
    for name in ["run", "contacts", "grasps", "motion", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--window", action="store_true")
    p.add_argument("--hoi-upstream", type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.workers < 1:
        p.error("workers must be positive")
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    jobs = [
        (
            a.run.resolve(),
            a.contacts / source.name,
            a.grasps / source.name,
            source,
            out / source.name,
            a.window,
            a.hoi_upstream,
        )
        for source in sorted(a.motion.iterdir())
        if (source / "config.json").exists()
    ]
    if a.workers == 1:
        for args in jobs:
            print(*run_job(args), flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for result in pool.map(run_job, jobs):
                print(*result, flush=True)


if __name__ == "__main__":
    main()
