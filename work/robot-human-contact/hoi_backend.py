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
        extension="upright root, native-hand scene constraints, source frame dt, reject failed window immediately",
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
):
    sys.path.insert(0, str(upstream))
    import casadi as ca
    import mujoco
    import pinocchio as pin
    from hoi_retarget.config import ProjectionConfig

    out = Path(output)
    urdf = out / "worker.urdf"
    export_urdf(xml, urdf)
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
            cfg.object, pin_orient_links=tuple(s + "_hand" for s in targets)
        ),
    )
    projector = Projector(cfg, min_object_height=-10)
    robot = projector.robot
    names = [
        model.joint(j).name
        for j in range(model.njnt)
        if not model.joint(j).name.startswith("root_")
    ]
    ids = np.array([model.joint(name).qposadr[0] for name in names])
    links = list(cfg.object.pin_orient_links)
    n = len(initial)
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
        for link in links:
            mjb = model.body(link).id
            frame = robot.data.oMf[robot.model.getFrameId(link)]
            errors.append(np.linalg.norm(frame.translation - mjdata.xpos[mjb]))
            errors.append(
                np.linalg.norm(frame.rotation - mjdata.xmat[mjb].reshape(3, 3))
            )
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

    def constraints(opti, qtraj, prep, ws):
        for t in range(qtraj.shape[0]):
            # Upstream already hard-pins the entire boundary configuration.
            # Repeating its quaternion equalities creates a rank-deficient
            # constraint Jacobian. These frames satisfied the previous window.
            if ws > 0 and t < cfg.window.pin_frames:
                continue
            f = ws + t
            q = qtraj[t, :].T
            opti.subject_to(q[3:7] == ca.DM([0, 0, 0, 1]))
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
            if body_collision_limit is not None:
                for ga, gb in body_collision_limit.geom_id_pairs:
                    A, B = proxy(ga, q), proxy(gb, q)
                    if A[0] == "box":
                        A, B = B, A
                    if A[0] != "capsule":
                        raise ValueError(
                            "Need at least one capsule/sphere per proxy pair"
                        )
                    for alpha in np.linspace(0, 1, 9):
                        point = (1 - alpha) * A[1] + alpha * A[2]
                        opti.subject_to(point_distance(point, B) >= A[3] + 0.003)
            for body in hand_names:
                pts = surface_limit.samples[body][f]
                # Deterministic samples shared across all tasks. Full skin QA follows.
                pts = pts[np.linspace(0, len(pts) - 1, min(24, len(pts))).astype(int)]
                p = robot.world_pos(body, q)
                R = robot.world_rotmat(body, q)
                for point in pts:
                    xyz = p + R @ ca.DM(point)
                    for T, lo, hi, sdf in fields:
                        local = ca.DM(T[f, :3, :3].T) @ (xyz - ca.DM(T[f, :3, 3]))
                        clipped = ca.fmin(ca.fmax(local, ca.DM(lo)), ca.DM(hi))
                        dist = sdf(clipped) + ca.sqrt(
                            ca.sumsqr(local - clipped) + 1e-12
                        )
                        opti.subject_to(dist >= -0.001)
                    for bounds in surface_limit.supports:
                        lo, hi = bounds
                        b = ca.fabs(xyz - ca.DM((lo + hi) / 2)) - ca.DM((hi - lo) / 2)
                        dist = ca.sqrt(ca.sumsqr(ca.fmax(b, 0)) + 1e-12) + ca.fmin(
                            ca.mmax(b), 0
                        )
                        opti.subject_to(dist >= -0.001)

    projector.worker_constraints = constraints
    pos = np.stack([targets[s][:, :3, 3] for s in targets], 1)
    rot = np.stack(
        [
            Rotation.from_matrix(targets[s][:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
            for s in targets
        ],
        1,
    )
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
        object_contact_sequence=np.ones(n),
        object_ground_contact_sequence=np.zeros(n),
        contact_link_names=links,
        per_link_contact_flags=np.ones((n, len(links)), bool),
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
                    object_reference="world contact coordinates; source object poses unchanged",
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
