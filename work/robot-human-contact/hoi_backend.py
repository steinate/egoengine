"""Worker adapter to HOI-Retarget's actual Pinocchio/CasADi/IPOPT window solver.

The upstream objective, window scheduling and IPOPT invocation are reused.
An explicit extension hook adds Worker scene constraints.
It is not an unmodified upstream benchmark; provenance records both sources.
"""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
import sys
import types
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_urdf(xml, output, velocity=120.0):
    """Split MJCF multi-axis joints into equivalent URDF serial links.

    The three root slides become the upstream model's free-flyer translation.
    FK is checked independently against MuJoCo before any optimization.
    """
    root = ET.Element("robot", name="worker")
    ET.SubElement(root, "link", name="avatar")

    def joint(
        parent,
        child,
        name,
        kind="fixed",
        xyz="0 0 0",
        rpy="0 0 0",
        axis=None,
        limits=None,
    ):
        ET.SubElement(root, "link", name=child)
        j = ET.SubElement(root, "joint", name=name, type=kind)
        ET.SubElement(j, "parent", link=parent)
        ET.SubElement(j, "child", link=child)
        ET.SubElement(j, "origin", xyz=xyz, rpy=rpy)
        if axis is not None:
            ET.SubElement(j, "axis", xyz=axis)
            ET.SubElement(
                j,
                "limit",
                lower=str(limits[0]),
                upper=str(limits[1]),
                velocity=str(np.deg2rad(velocity)),
                effort="100",
            )

    def visit(node, parent):
        name = node.get("name")
        q = np.fromstring(node.get("quat", "1 0 0 0"), sep=" ")
        rpy = " ".join(map(str, Rotation.from_quat(q[[1, 2, 3, 0]]).as_euler("xyz")))
        joints = node.findall("joint")
        mount = name + "_mount" if joints else name
        joint(parent, mount, name + "_origin", xyz=node.get("pos", "0 0 0"), rpy=rpy)
        parent = mount
        for i, item in enumerate(joints):
            if np.linalg.norm(np.fromstring(item.get("pos", "0 0 0"), sep=" ")) > 1e-10:
                raise ValueError("Nonzero joint offsets need an explicit adapter")
            child = name if i == len(joints) - 1 else name + "_axis" + str(i)
            if item.get("type", "hinge") != "hinge":
                raise ValueError("Only arm hinge joints are exported")
            joint(
                parent,
                child,
                item.get("name"),
                "revolute",
                axis=item.get("axis", "0 0 1"),
                limits=np.fromstring(item.get("range"), sep=" "),
            )
            parent = child
        for child in node.findall("body"):
            visit(child, name)

    avatar = xml.find("worldbody/body[@name='avatar']")
    for child in avatar.findall("body"):
        visit(child, "avatar")
    ET.ElementTree(root).write(output, encoding="unicode")


def load_projector(upstream):
    from upstream import verify

    source_lock = verify(Path(upstream).parent, ["hoi-retarget"])
    sys.path.insert(0, str(upstream))
    from hoi_retarget.optimization.window import PinocchioMotionProjectorWindow

    # Keep upstream intact. Inject an explicit extension hook into a
    # separately loaded module, and record hashes of original + adapted source.
    source = Path(upstream) / "hoi_retarget/optimization/window.py"
    original = source.read_text()
    anchor = "        opti.minimize(total_cost)"
    if original.count(anchor) != 1:
        raise RuntimeError("Upstream interface changed; review adapter")
    adapted = original.replace(
        anchor, "        self.worker_constraints(opti, q_traj, prep, ws)\n" + anchor
    )
    time_anchor = "            tg = ws + t  # global frame index"
    if adapted.count(time_anchor) != 1:
        raise RuntimeError("Upstream time interface changed; review adapter")
    adapted = adapted.replace(
        time_anchor, time_anchor + "\n            dt = self.worker_dt[tg]"
    )
    # Eliminate the already-fixed upright quaternion instead of making IPOPT
    # differentiate four redundant variables per frame and enforce equalities.
    # The objective, joints, translations and resulting full q are unchanged.
    replacements = {
        "        q_traj = opti.variable(W, nq)": "        q_free = opti.variable(W, nq - 4)\n"
        "        q_traj = ca.horzcat(q_free[:, :3], ca.DM(np.tile([0., 0., 0., 1.], (W, 1))), q_free[:, 3:])",
        '        self._analysis.add_variable("q_traj", (W, nq))': '        self._analysis.add_variable("q_free", (W, nq - 4))',
        '                opti.subject_to(q_traj[t, :] == ca.DM(accumulated["q"][tg, :]).T)': '                opti.subject_to(q_free[t, :] == ca.DM(np.r_[accumulated["q"][tg, :3], accumulated["q"][tg, 7:]]).T)',
        '        opti.set_initial(q_traj, accumulated["q"][ws:we])': '        opti.set_initial(q_free, np.concatenate([accumulated["q"][ws:we, :3], accumulated["q"][ws:we, 7:]], axis=1))',
        "        except RuntimeError as e:": "        except RuntimeError as e:\n            self.worker_failure(opti, ws, we)",
    }
    for before, after in replacements.items():
        if adapted.count(before) != 1:
            raise RuntimeError("Upstream fixed-variable interface changed: " + before)
        adapted = adapted.replace(before, after)
    module = types.ModuleType("worker_hoi_window")
    module.__file__ = str(source)
    exec(compile(adapted, str(source), "exec"), module.__dict__)

    class WorkerProjector(module.PinocchioMotionProjectorWindow):
        def _solve_window(self, *args, **kwargs):
            result = super()._solve_window(*args, **kwargs)
            if result is None:
                # A failed window is not an acceptable boundary for the next.
                # Fail this clip immediately; the batch proceeds to other jobs.
                raise RuntimeError("Official HOI window failed; no reference fallback")
            return result

    return WorkerProjector, dict(
        upstream=source_lock,
        official_window_sha256=sha(source),
        adapted_window_sha256=hashlib.sha256(adapted.encode()).hexdigest(),
        adapter_sha256=sha(__file__),
        extension="eliminated upright quaternion, native-hand scene constraints, source frame dt, reject failed window immediately",
    )


def add_contact_frames(urdf, targets, pads, active):
    """Expose native fitted pad points as official solver contact links.

    One fixed pair per distinct grasp, activated only in its source hold phase.
    Wrist targets are not contact points: forcing them onto the object removes
    useful rotation about the pinch axis and can break an otherwise valid grip.
    """
    tree = ET.parse(urdf)
    root = tree.getroot()
    links, positions, orientations, flags, definitions = [], [], [], [], []
    for side, T in targets.items():
        P = np.asarray(pads[side], dtype=float)
        mask = np.asarray(active[side], dtype=bool)
        if P.shape != (len(T), 2, 3) or mask.shape != (len(T),):
            raise ValueError("Invalid native pad trajectory or contact phase")
        if not np.isfinite(P).all() or not np.isfinite(T).all():
            raise ValueError("Nonfinite native contact reference")
        unique, assignment = np.unique(
            P.reshape(len(T), 6), axis=0, return_inverse=True
        )
        for group, pair in enumerate(unique.reshape(-1, 2, 3)):
            phase = mask & (assignment == group)
            if not phase.any():
                continue
            for finger, pad in enumerate(pair):
                name = f"{side}_contact_{group}_{finger}"
                ET.SubElement(root, "link", name=name)
                joint = ET.SubElement(root, "joint", name=name + "_fixed", type="fixed")
                ET.SubElement(joint, "parent", link=side + "_hand")
                ET.SubElement(joint, "child", link=name)
                ET.SubElement(joint, "origin", xyz=" ".join(map(str, pad)), rpy="0 0 0")
                links.append(name)
                positions.append(
                    np.einsum("nij,j->ni", T[:, :3, :3], pad) + T[:, :3, 3]
                )
                orientations.append(
                    Rotation.from_matrix(T[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
                )
                flags.append(phase)
                definitions.append(
                    dict(
                        link=name,
                        parent=side + "_hand",
                        local_pad_m=pad.tolist(),
                        active_frames=int(phase.sum()),
                    )
                )
    if not links:
        raise ValueError(
            "No active source contacts; refusing wrist-as-contact fallback"
        )
    tree.write(urdf, encoding="unicode")
    return (
        links,
        np.stack(positions, 1),
        np.stack(orientations, 1),
        np.stack(flags, 1),
        definitions,
    )


def solve(
    upstream,
    model,
    xml,
    initial,
    times,
    targets,
    surface_limit,
    output,
    body_collision_limit=None,
    contact_pads=None,
    contact_active=None,
):
    sys.path.insert(0, str(upstream))
    import casadi as ca
    import mujoco
    import pinocchio as pin
    from hoi_retarget.config import ProjectionConfig

    out = Path(output)
    urdf = out / "worker.urdf"
    export_urdf(xml, urdf)
    n = len(initial)
    if contact_pads is None or contact_active is None:
        raise ValueError(
            "Explicit native contact pads and source contact phases are required"
        )
    links, pos, rot, contact_flags, contact_definitions = add_contact_frames(
        urdf, targets, contact_pads, contact_active
    )
    Projector, provenance = load_projector(upstream)
    cfg = ProjectionConfig(urdf_path=str(urdf), base_body_name="avatar")
    cfg = replace(
        cfg,
        foot_contact=replace(cfg.foot_contact, enabled=False),
        tracking=replace(cfg.tracking, link_weights_world={}, link_weights_base={}),
        smoothness=replace(
            cfg.smoothness,
            # Upright orientation is hard-fixed below. The upstream angular
            # velocity log map has a singular derivative at exactly identity;
            # enforce translation speed directly without invoking that map.
            base_velocity_limits=False,
            base_lin_vel_max=0.03,
            base_ang_vel_max=0.01,
        ),
        window=replace(
            cfg.window, max_wall_time=120.0, keep_last_iterate_on_failure=False
        ),
        object=replace(
            cfg.object,
            pin_orient_links=tuple(links),
            # Two pads share one wrist orientation; preserve its total weight.
            pin_orient_w=cfg.object.pin_orient_w / 2,
        ),
    )
    projector = Projector(cfg, min_object_height=-10)
    failures = []

    def record_failure(opti, start, end):
        stats = opti.stats()
        info = dict(
            start=start,
            end=end,
            status=stats.get("return_status"),
            iterations=stats.get("iter_count"),
        )
        for key in ("inf_pr", "inf_du"):
            values = stats.get("iterations", {}).get(key, [])
            if len(values):
                info[key] = float(values[-1])
        failures.append(info)

    projector.worker_failure = record_failure
    robot = projector.robot
    names = [
        model.joint(j).name
        for j in range(model.njnt)
        if not model.joint(j).name.startswith("root_")
    ]
    ids = np.array([model.joint(name).qposadr[0] for name in names])
    dt = np.diff(np.asarray(times, dtype=np.float64))
    if len(dt) == 0 or not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("Need finite, strictly increasing source timestamps")
    if not np.allclose(dt, np.median(dt), rtol=0.001, atol=1e-8):
        raise ValueError(
            "Nonuniform source timeline needs a variable-step smoothness adapter; never resample silently"
        )
    # Float32 recorded times have microsecond-scale quantization. Keep every
    # original timestamp and use its actual delta for velocity limits/costs.
    # The upstream finite-difference smoothness stencil is retained only for
    # nominally uniform recordings (<= 0.1% delta variation).
    projector.worker_dt = np.r_[dt[0], dt]
    # Independent FK check over every reference frame, plus random configurations.
    mjdata = mujoco.MjData(model)
    errors = []
    rng = np.random.default_rng(27)
    probes = np.vstack(
        [
            initial[:: max(1, n // 20)],
            rng.uniform(model.jnt_range[:, 0], model.jnt_range[:, 1], (20, model.nq)),
        ]
    )
    for pose in probes:
        q = pin.neutral(robot.model)
        q[:3] = pose[:3]
        for name, idx in zip(names, ids):
            q[robot.dof_name_to_index[name]] = pose[idx]
        robot.compute_kinematics(q)
        mjdata.qpos[:] = pose
        mujoco.mj_forward(model, mjdata)
        for link in (s + "_hand" for s in targets):
            mjb = model.body(link).id
            frame = robot.data.oMf[robot.model.getFrameId(link)]
            errors.append(np.linalg.norm(frame.translation - mjdata.xpos[mjb]))
            errors.append(
                np.linalg.norm(frame.rotation - mjdata.xmat[mjb].reshape(3, 3))
            )
        for definition in contact_definitions:
            mjb = model.body(definition["parent"]).id
            expected = mjdata.xpos[mjb] + mjdata.xmat[mjb].reshape(3, 3) @ np.asarray(
                definition["local_pad_m"]
            )
            frame = robot.data.oMf[robot.model.getFrameId(definition["link"])]
            errors.append(np.linalg.norm(frame.translation - expected))
    if max(errors) > 1e-7:
        raise RuntimeError("Worker URDF/native FK disagreement: " + str(max(errors)))

    hand_names = list(surface_limit.samples)
    # Reuse the exact source SDF arrays, not a generic object primitive.
    fields = []
    for i, path in enumerate(surface_limit.field_paths):
        field = np.load(path)
        grids = [
            np.linspace(field["lo"][k], field["hi"][k], field["dist"].shape[2 - k])
            for k in range(3)
        ]
        f = ca.interpolant(
            "sdf" + str(i),
            "linear",
            grids,
            field["dist"].transpose(2, 1, 0).ravel(order="F"),
        )
        fields.append((field["T"], field["lo"], field["hi"], f))

    # Same torso/arm/table/camera proxy pairs used by independent MuJoCo QA.
    # Sampled capsule constraints supplement full native-hand SDF constraints.
    mjdata.qpos[:] = np.zeros(model.nq)
    mujoco.mj_forward(model, mjdata)

    def proxy(gid, q):
        bid = model.geom_bodyid[gid]
        name = model.body(bid).name
        if name in robot.fk_world_pos:
            p, R = robot.world_pos(name, q), robot.world_rotmat(name, q)
        else:
            p, R = ca.DM(mjdata.xpos[bid]), ca.DM(mjdata.xmat[bid].reshape(3, 3))
        p = p + R @ ca.DM(model.geom_pos[gid])
        R = R @ ca.DM(
            Rotation.from_quat(model.geom_quat[gid][[1, 2, 3, 0]]).as_matrix()
        )
        size = model.geom_size[gid]
        kind = model.geom_type[gid]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            return "box", p, R, size
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            return "capsule", p, p, size[0]
        if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            axis = R[:, 2] * size[1]
            return "capsule", p - axis, p + axis, size[0]
        raise ValueError("Unsupported body collision proxy")

    def point_distance(point, geometry):
        kind, a, b, r = geometry
        if kind == "box":
            local = b.T @ (point - a)
            d = ca.fabs(local) - ca.DM(r)
            return ca.sqrt(ca.sumsqr(ca.fmax(d, 0)) + 1e-12) + ca.fmin(ca.mmax(d), 0)
        segment = b - a
        t = ca.fmin(
            ca.fmax(ca.dot(point - a, segment) / (ca.sumsqr(segment) + 1e-12), 0), 1
        )
        return ca.sqrt(ca.sumsqr(point - a - t * segment) + 1e-12) - r

    # Reuse one differentiable scene function across all source frames. Building
    # thousands of equivalent scalar graphs inside every window dominated graph
    # construction and repeated Hessian evaluation; this changes no residuals.
    q_scene = ca.MX.sym("q_scene", robot.model.nq)
    body_residuals = []
    if body_collision_limit is not None:
        for ga, gb in body_collision_limit.geom_id_pairs:
            A, B = proxy(ga, q_scene), proxy(gb, q_scene)
            if A[0] == "box":
                A, B = B, A
            if A[0] != "capsule":
                raise ValueError("Need at least one capsule/sphere per proxy pair")
            for alpha in np.linspace(0, 1, 9):
                point = (1 - alpha) * A[1] + alpha * A[2]
                body_residuals.append(point_distance(point, B) - A[3] - 0.003)
    body_function = (
        ca.Function(
            "body_clearance", [q_scene], [ca.vertcat(*body_residuals)], {"cse": True}
        )
        if body_residuals
        else None
    )
    sample_ids = {
        body: np.linspace(
            0,
            surface_limit.samples[body].shape[1] - 1,
            min(24, surface_limit.samples[body].shape[1]),
        ).astype(int)
        for body in hand_names
    }
    point_args = [
        ca.MX.sym("pts_" + body, 3, len(sample_ids[body])) for body in hand_names
    ]
    pose_args = [ca.MX.sym("pose_" + str(i), 3, 4) for i in range(len(fields))]
    hand_residuals = []
    for body, pts in zip(hand_names, point_args):
        p = robot.world_pos(body, q_scene)
        R = robot.world_rotmat(body, q_scene)
        for i in range(pts.shape[1]):
            xyz = p + R @ pts[:, i]
            for (_, lo, hi, sdf), T in zip(fields, pose_args):
                local = T[:, :3].T @ (xyz - T[:, 3])
                clipped = ca.fmin(ca.fmax(local, ca.DM(lo)), ca.DM(hi))
                dist = sdf(clipped) + ca.sqrt(ca.sumsqr(local - clipped) + 1e-12)
                hand_residuals.append(dist + 0.001)
            for bounds in surface_limit.supports:
                lo, hi = bounds
                b = ca.fabs(xyz - ca.DM((lo + hi) / 2)) - ca.DM((hi - lo) / 2)
                dist = ca.sqrt(ca.sumsqr(ca.fmax(b, 0)) + 1e-12) + ca.fmin(
                    ca.mmax(b), 0
                )
                hand_residuals.append(dist + 0.001)
    hand_function = (
        ca.Function(
            "hand_clearance",
            [q_scene, *point_args, *pose_args],
            [ca.vertcat(*hand_residuals)],
            {"cse": True},
        )
        if hand_residuals
        else None
    )

    def constraints(opti, qtraj, prep, ws):
        for t in range(qtraj.shape[0]):
            if ws > 0 and t < cfg.window.pin_frames:
                continue
            f = ws + t
            q = qtraj[t, :].T
            opti.subject_to(opti.bounded(-0.12, q[:3], 0.12))
            if t:
                translation_delta = q[:3] - qtraj[t - 1, :3].T
                opti.subject_to(
                    opti.bounded(
                        -0.03 * projector.worker_dt[f],
                        translation_delta,
                        0.03 * projector.worker_dt[f],
                    )
                )
            if body_function is not None:
                opti.subject_to(body_function(q) >= 0)
            if hand_function is not None:
                args = [
                    surface_limit.samples[body][f, sample_ids[body]].T
                    for body in hand_names
                ]
                args.extend(T[f, :3, :] for T, *_ in fields)
                opti.subject_to(hand_function(q, *args) >= 0)

    projector.worker_constraints = constraints
    motion = dict(
        fps=float(1 / np.median(dt)),
        root_pos=initial[:, :3],
        root_rot=np.tile([1.0, 0, 0, 0], (n, 1)),
        dof_pos=initial[:, ids],
        dof_names=names,
        object_pos=np.zeros((n, 3)),
        object_rot=np.tile([1.0, 0, 0, 0], (n, 1)),
        link_body_list=links,
        world_body_pos=pos,
        world_body_orient=rot,
        local_body_pos=pos,
        local_body_orient=rot,
        object_contact_sequence=contact_flags.any(1),
        object_ground_contact_sequence=np.zeros(n),
        contact_link_names=links,
        per_link_contact_flags=contact_flags,
        fixed_contact_points_per_frame_in_object_frame=pos,
    )
    try:
        result = projector.project_motion(motion)
    finally:
        # Preserve window failures and the exact common policy even if upstream
        # raises before producing a result. No failed trajectory is exported.
        (out / "hoi-backend.json").write_text(
            json.dumps(
                dict(
                    provenance=provenance,
                    solver_configuration=asdict(cfg),
                    source_dt_range_s=[float(dt.min()), float(dt.max())],
                    source_timestamps_resampled=False,
                    fk_error_max=max(errors),
                    windows=projector.window_status,
                    failed_window_diagnostics=failures,
                    object_reference="world contact coordinates; source object poses unchanged",
                    contact_frames=contact_definitions,
                    contact_semantics="native fitted thumb/index pads, source hold phases only",
                    full_skin_verification_required=True,
                    body_proxy_constraints=body_collision_limit is not None,
                ),
                indent=2,
                default=str,
            )
        )
    if any(w["status"] != "solved" for w in projector.window_status):
        raise RuntimeError(
            "Official solver left failed/capped windows; refusing partial reference fallback"
        )
    qout = initial.copy()
    qout[:, :3] = result["root_pos"]
    qout[:, ids] = result["dof_pos"]
    if not np.isfinite(qout).all():
        raise RuntimeError("Nonfinite official solver output")
    return qout, projector.window_status
