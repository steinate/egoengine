"""Worker adapter to HOI-Retarget's actual Pinocchio/CasADi/IPOPT window solver.

The upstream objective, window scheduling and IPOPT invocation are reused.
An explicit extension hook adds Worker scene constraints.
It is not an unmodified upstream benchmark; provenance records both sources.
"""

from visual_policy import PROFILE
from motion_policy import ROOT_RANGE_M, ROOT_SPEED_M_S, WINDOW_FRAMES, WINDOW_SECONDS
from wrist_limit import specifications, PALM_BEND_DEGREES, PALM_POSTURE_COST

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
    from least_squares_hessian import expose_residuals

    residual_source, residual_term_count = expose_residuals(original)
    anchor = "        opti.minimize(total_cost)"
    if original.count(anchor) != 1:
        raise RuntimeError("Upstream interface changed; review adapter")
    adapted = residual_source.replace(
        anchor,
        "        self.worker_constraints(opti, q_traj, prep, ws)\n"
        "        total_cost += self.worker_tracking(q_traj, ws)\n"
        "        worker_residuals.extend(self.worker_tracking_residuals)\n" + anchor,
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
        '        opti.solver("ipopt", ipopt_opts)': '        ipopt_opts.update(self.worker_ipopt_options)\n        ipopt_opts.update(self.worker_hessian_options(opti, worker_residuals))\n        opti.solver("ipopt", ipopt_opts)',
    }
    for before, after in replacements.items():
        if adapted.count(before) != 1:
            raise RuntimeError("Upstream fixed-variable interface changed: " + before)
        adapted = adapted.replace(before, after)
    module = types.ModuleType("worker_hoi_window")
    module.__file__ = str(source)
    exec(compile(adapted, str(source), "exec"), module.__dict__)

    class WorkerProjector(module.PinocchioMotionProjectorWindow):
        def _solve_window(self, prep, ws, we, accumulated):
            try:
                return self._solve_window_attempts(prep, ws, we, accumulated)
            except RuntimeError as exc:
                recoverable = (
                    "Official HOI window failed",
                    "Native skin collision remained",
                    "Converged solver result failed",
                )
                if not any(text in str(exc) for text in recoverable):
                    raise
                # A feasible pinned overlap can still trap a causal window on
                # the wrong side of a future obstacle. Replan one prior stride
                # jointly instead of retrying the same locked boundary forever.
                stride = self.cfg.window.window_size - self.cfg.window.overlap
                start = max(0, ws - stride)
                end = we if start < ws else min(len(accumulated["q"]), we + stride)
                if start == ws and end == we:
                    raise
                for report in self.window_status:
                    if (
                        report["start"] == ws
                        and report["end"] == we
                        and report["status"] not in ("solved", "feasible_iterate")
                    ):
                        report["retry_scheduled"] = True
                        report["expanded_horizon"] = [start, end]
                original = self.cfg
                self.cfg = replace(
                    original,
                    window=replace(
                        original.window,
                        max_wall_time=original.window.max_wall_time
                        * (end - start)
                        / (we - ws),
                    ),
                )
                print(
                    "    Automatic overlap replan",
                    (ws, we),
                    "->",
                    (start, end),
                    flush=True,
                )
                try:
                    result = self._solve_window_attempts(prep, start, end, accumulated)
                finally:
                    self.cfg = original
                pin = original.window.pin_frames if start else 0
                accumulated["q"][start + pin : end] = result["q"][pin:]
                self.window_status[-1]["replanned_range"] = [start + pin, end]
                return {"q": accumulated["q"][ws:we].copy()}

        def _solve_window_attempts(self, prep, ws, we, accumulated):
            working = dict(accumulated)
            working["q"] = accumulated["q"].copy()
            for attempt in range(3):
                self.worker_select_witnesses(working["q"][ws:we], ws)
                self.worker_feasible_candidate = None
                self.worker_retry_candidate = None
                result = super()._solve_window(prep, ws, we, working)
                if result is None and self.worker_feasible_candidate is not None:
                    self.window_status[-1]["numerical_status"] = self.window_status[-1][
                        "status"
                    ]
                    self.window_status[-1]["status"] = "feasible_iterate"
                    self.window_status[-1]["optimality_converged"] = False
                    result = {"q": self.worker_feasible_candidate}
                if result is None:
                    if self.worker_retry_candidate is not None and attempt < 2:
                        self.window_status[-1]["retry_scheduled"] = True
                        working["q"][ws:we] = self.worker_retry_candidate
                        pin = self.cfg.window.pin_frames if ws else 0
                        working["q"][ws : ws + pin] = accumulated["q"][ws : ws + pin]
                        self.worker_warm_start(working["q"], ws, we)
                        print(
                            "    Finite failed iterate used only as a bounded retry seed",
                            flush=True,
                        )
                        continue
                    raise RuntimeError(
                        "Official HOI window failed; no reference fallback"
                    )
                safety = self.worker_verify_candidate(result["q"], ws)
                self.window_status[-1]["independent_candidate_checks"] = safety
                if not safety["passed"]:
                    self.window_status[-1]["status"] = "candidate_rejected"
                    if attempt < 2:
                        self.window_status[-1]["retry_scheduled"] = True
                        working["q"][ws:we] = result["q"]
                        self.worker_warm_start(working["q"], ws, we)
                        continue
                    raise RuntimeError(
                        "Converged solver result failed independent contact/constraint checks"
                    )
                check = self.worker_review_skin(result["q"], ws)
                self.window_status[-1]["native_skin_review"] = check
                self.window_status[-1]["collision_attempt"] = attempt + 1
                if check["passed"]:
                    return result
                working["q"][ws:we] = result["q"]
                print(
                    "    Full native skin found collision witnesses; re-solving common window",
                    check,
                    flush=True,
                )
            raise RuntimeError(
                "Native skin collision remained after automatic witness refinement"
            )

    return WorkerProjector, dict(
        upstream=source_lock,
        official_window_sha256=sha(source),
        adapted_window_sha256=hashlib.sha256(adapted.encode()).hexdigest(),
        adapter_sha256=sha(__file__),
        upstream_residual_terms=residual_term_count,
        hessian="exact Lagrangian Hessian on adaptive collision active set",
        hessian_adapter_sha256=sha(
            Path(__file__).with_name("least_squares_hessian.py")
        ),
        collision_witness_sha256=sha(Path(__file__).with_name("collision_witness.py")),
        extension="adaptive full-skin collision witnesses, short windows, native pad contacts, phase-aware Cartesian tracking, source frame dt, exact sparse Hessian; budget iterates require explicit feasibility/contact checks",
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
    closure_weight=None,
    task_costs=None,
):
    sys.path.insert(0, str(upstream))
    import casadi as ca
    import mujoco
    import pinocchio as pin
    from hoi_retarget.config import ProjectionConfig

    if task_costs is None:
        from solve_motion import RULE

        task_costs = RULE
    if contact_pads is None or contact_active is None:
        raise ValueError(
            "Explicit native contact pads and source contact phases are required"
        )
    if closure_weight is None:
        closure_weight = {
            side: np.asarray(mask, dtype=float) for side, mask in contact_active.items()
        }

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
            base_lin_vel_max=ROOT_SPEED_M_S,
            base_ang_vel_max=0.01,
        ),
        window=replace(
            cfg.window,
            window_size=WINDOW_FRAMES,
            max_wall_time=WINDOW_SECONDS,
            keep_last_iterate_on_failure=False,
        ),
        object=replace(
            cfg.object,
            pin_orient_links=tuple(links),
            # Mink task costs multiply residuals before squaring. Preserve that
            # common policy when adapting it to scalar NLP objective weights.
            contact_weight=task_costs["contact_cost"] ** 2,
            # Two pads share one wrist orientation; preserve its total weight.
            pin_orient_w=task_costs["wrist_orientation_cost"] ** 2 / 2,
        ),
    )
    projector = Projector(cfg, min_object_height=-10)
    projector.worker_ipopt_options = {}
    # Active-object pruning makes the exact Lagrangian Hessian affordable.
    # Preserve nonlinear collision curvature: objective-only GN can stall at
    # active mesh corners even when the current iterate is already feasible.
    projector.worker_hessian_options = lambda opti, residuals: {}
    failures = []
    spans = []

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
        try:
            values = np.asarray(opti.debug.value(opti.g)).ravel()
            low = np.asarray(opti.debug.value(opti.lbg)).ravel()
            high = np.asarray(opti.debug.value(opti.ubg)).ravel()
            violation = np.maximum(np.maximum(low - values, values - high), 0)
            info["largest_constraint_violations"] = []
            for idx in np.argsort(violation)[-20:][::-1]:
                label = dict(kind="upstream_joint_or_velocity_or_pinned")
                for span in spans:
                    if span["start"] <= idx < span["end"]:
                        label = {
                            k: v
                            for k, v in span.items()
                            if k not in ("start", "end", "labels")
                        }
                        if span.get("labels"):
                            label["detail"] = span["labels"][idx - span["start"]]
                        break
                info["largest_constraint_violations"].append(
                    dict(index=int(idx), amount=float(violation[idx]), **label)
                )
            # Preserve the numerical-failure iterate for audit. Only the separate
            # feasibility gate below can admit it for subsequent full-clip QA.
            free = np.asarray(opti.debug.value(opti.x)).reshape(
                end - start, -1, order="F"
            )
            np.savez_compressed(
                out / f"failed-window-{start:05d}-{end:05d}.npz",
                q_free=free,
                constraint_values=values,
                lower=low,
                upper=high,
            )
            full = np.c_[
                free[:, :3],
                np.tile([0.0, 0.0, 0.0, 1.0], (end - start, 1)),
                free[:, 3:],
            ]
            if np.isfinite(full).all():
                projector.worker_retry_candidate = full
            safety = verify_candidate(full, start)
            safety["original_constraint_violation_max"] = float(np.max(violation))
            safety["passed"] = bool(
                safety["passed"]
                and np.isfinite(violation).all()
                and np.max(violation) <= 1e-5
            )
            info["candidate_checks"] = safety
            if (
                stats.get("return_status")
                in ("Maximum_WallTime_Exceeded", "Maximum_Iterations_Exceeded")
                and safety["passed"]
            ):
                projector.worker_feasible_candidate = full
        except Exception as exc:
            info["diagnostic_error"] = repr(exc)
        failures.append(info)

    projector.worker_failure = record_failure
    robot = projector.robot
    wrist_specs = specifications(model)
    if len(wrist_specs) != len(targets):
        raise ValueError("Missing native wrist cone constraints")

    def tracking(qtraj, ws):
        residuals = []
        for t in range(qtraj.shape[0]):
            if ws > 0 and t < cfg.window.pin_frames:
                continue
            f = ws + t
            q = qtraj[t, :].T
            for spec in wrist_specs:
                a = robot.world_rotmat(spec["forearm"], q) @ ca.DM(spec["forearm_axis"])
                b = robot.world_rotmat(spec["hand"], q) @ ca.DM(spec["palm_axis"])
                residuals.append(PALM_POSTURE_COST * (a - b))
            for side, T in targets.items():
                phase = float(closure_weight[side][f])
                weight = 100 * (1 - phase) + task_costs["wrist_position_cost"] * phase
                error = robot.world_pos(side + "_hand", q) - ca.DM(T[f, :3, 3])
                residuals.append(weight * error)
                # Native wrist orientation remains a soft seed, not a grasp
                # point. The held pad-pair objective is much stronger.
                R = robot.world_rotmat(side + "_hand", q)
                residuals.append(
                    np.sqrt(1 - phase)
                    * task_costs["wrist_orientation_cost"]
                    * ca.vec(R - ca.DM(T[f, :3, :3]))
                )
        projector.worker_tracking_residuals = residuals
        return ca.sumsqr(ca.vertcat(*residuals))

    projector.worker_tracking = tracking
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

    def warm_start(qs, start, end):
        # Upstream seeds the unpinned tail from coarse IK, which can jump far
        # from the corrected overlap. Project only this numerical initializer
        # onto the same joint/root bounds and source-time velocity envelope.
        # Contact targets, source trajectory and accepted overlap stay intact.
        from window_acceptance import bounded_warm_start

        lower, upper = robot.q_lower.copy(), robot.q_upper.copy()
        velocity = np.zeros(robot.nq)
        lower[:3], upper[:3], velocity[:3] = -ROOT_RANGE_M, ROOT_RANGE_M, ROOT_SPEED_M_S
        lower[3:7] = upper[3:7] = [0.0, 0.0, 0.0, 1.0]
        for iq, iv in zip(robot.joint_q_indices, robot.joint_v_indices):
            velocity[iq] = robot.v_abs[iv]
        bounded_warm_start(
            qs[start:end],
            projector.worker_dt[start:end],
            lower,
            upper,
            velocity,
            cfg.window.pin_frames if start else 0,
        )

    projector.worker_warm_start = warm_start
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
    body_labels = []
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
                body_labels.append(
                    dict(
                        pair=[model.geom(ga).name, model.geom(gb).name],
                        sample=float(alpha),
                    )
                )
    for spec in wrist_specs:
        a = robot.world_rotmat(spec["forearm"], q_scene) @ ca.DM(spec["forearm_axis"])
        b = robot.world_rotmat(spec["hand"], q_scene) @ ca.DM(spec["palm_axis"])
        body_residuals.append(ca.dot(a, b) - np.cos(np.deg2rad(PALM_BEND_DEGREES)))
        body_labels.append(dict(kind="native_palm_forearm_cone", hand=spec["hand"]))
    body_function = (
        ca.Function(
            "body_clearance", [q_scene], [ca.vertcat(*body_residuals)], {"cse": True}
        )
        if body_residuals
        else None
    )
    from collision_witness import CollisionWitnesses

    witnesses = CollisionWitnesses(robot, surface_limit, count=24)
    projector.worker_select_witnesses = witnesses.select
    projector.worker_review_skin = witnesses.review
    point_args = [
        ca.MX.sym("pts_" + body, 3, witnesses.counts[body]) for body in hand_names
    ]
    # One callable per object: far objects do not enter the NLP graph. Every
    # source object is still checked by the all-vertex post-window review;
    # newly encountered collisions add their object back on the next attempt.
    field_functions, support_functions = [], []
    for index in range(len(fields) + len(surface_limit.supports)):
        is_field = index < len(fields)
        T_arg = ca.MX.sym("object_pose", 3, 4)
        residuals, labels = [], []
        for body, pts in zip(hand_names, point_args):
            origin, rotation = robot.world_pos(body, q_scene), robot.world_rotmat(
                body, q_scene
            )
            for i in range(pts.shape[1]):
                xyz = origin + rotation @ pts[:, i]
                if is_field:
                    _, lo, hi, sdf = fields[index]
                    local = T_arg[:, :3].T @ (xyz - T_arg[:, 3])
                    clipped = ca.fmin(ca.fmax(local, ca.DM(lo)), ca.DM(hi))
                    dist = sdf(clipped) + ca.sqrt(ca.sumsqr(local - clipped) + 1e-12)
                    label = dict(
                        body=body,
                        sample=i,
                        object=str(surface_limit.field_paths[index]),
                    )
                else:
                    support_index = index - len(fields)
                    lo, hi = surface_limit.supports[support_index]
                    box = ca.fabs(xyz - ca.DM((lo + hi) / 2)) - ca.DM((hi - lo) / 2)
                    dist = ca.sqrt(ca.sumsqr(ca.fmax(box, 0)) + 1e-12) + ca.fmin(
                        ca.mmax(box), 0
                    )
                    label = dict(body=body, sample=i, support=support_index)
                residuals.append(dist + PROFILE["solver_penetration_mm"] / 1000)
                labels.append(label)
        fn = ca.Function(
            "hand_clearance_" + str(index),
            [q_scene, *point_args, *([T_arg] if is_field else [])],
            [ca.vertcat(*residuals)],
            {"cse": True},
        )
        (field_functions if is_field else support_functions).append((fn, labels))

    def hand_expressions(q, f):
        args = [
            surface_limit.samples[b][f, witnesses.indices[b][f]].T for b in hand_names
        ]
        for index in witnesses.active_fields[f]:
            fn, labels = field_functions[index]
            yield fn(q, *args, fields[index][0][f, :3, :]), labels
        for fn, labels in support_functions:
            yield fn(q, *args), labels
        for body in hand_names:
            residuals, labels = [], []
            for vertex, normal, offset in witnesses.support_mesh.frame_planes(body, f):
                point = robot.world_pos(body, q) + robot.world_rotmat(body, q) @ ca.DM(
                    surface_limit.samples[body][f, vertex]
                )
                residuals.append(
                    ca.dot(ca.DM(normal), point)
                    - offset
                    + PROFILE["solver_penetration_mm"] / 1000
                )
                labels.append(dict(body=body, vertex=vertex, support_mesh_witness=True))
            if residuals:
                yield ca.vertcat(*residuals), labels

    def verify_candidate(qs, start):
        """Independent numerical check; never uses IPOPT's convergence flag.

        This is a window candidate gate, not complete-skin/visual acceptance.
        Infeasible or detached iterates cannot advance the trajectory.
        """
        from window_acceptance import check_candidate

        lower = robot.q_lower.copy()
        upper = robot.q_upper.copy()
        velocity = np.zeros(robot.nq)
        lower[:3], upper[:3], velocity[:3] = -ROOT_RANGE_M, ROOT_RANGE_M, ROOT_SPEED_M_S
        lower[3:7] = upper[3:7] = [0.0, 0.0, 0.0, 1.0]
        for iq, iv in zip(robot.joint_q_indices, robot.joint_v_indices):
            velocity[iq] = robot.v_abs[iv]

        def margin(i, q):
            f = start + i
            value = 1.0
            if body_function is not None:
                value = min(value, float(np.asarray(body_function(q)).min()))
            for values, _ in hand_expressions(q, f):
                value = min(value, float(np.asarray(values).min()))
            return value

        def gap(i, q):
            f = start + i
            return max(
                [
                    float(
                        np.linalg.norm(
                            np.asarray(robot.world_pos(link, q)).ravel() - pos[f, c]
                        )
                    )
                    for c, link in enumerate(links)
                    if contact_flags[f, c]
                ]
                or [0.0]
            )

        return check_candidate(
            qs,
            projector.worker_dt[start + 1 : start + len(qs)],
            lower,
            upper,
            velocity,
            margin,
            gap,
        )

    projector.worker_verify_candidate = verify_candidate

    def constraints(opti, qtraj, prep, ws):
        spans.clear()

        def add(expression, frame, kind, labels=None):
            start = opti.ng
            opti.subject_to(expression)
            spans.append(
                dict(start=start, end=opti.ng, frame=frame, kind=kind, labels=labels)
            )

        for t in range(qtraj.shape[0]):
            if ws > 0 and t < cfg.window.pin_frames:
                continue
            f = ws + t
            q = qtraj[t, :].T
            add(opti.bounded(-ROOT_RANGE_M, q[:3], ROOT_RANGE_M), f, "root_bounds")
            # Tracking weights alone let the optimizer trade away a real grasp
            # for smoother joints. Keep demonstrated active contacts within a
            # shared profile box, in millimetre-scaled residuals.
            # This applies to every object and source hold phase identically.
            for c, link in enumerate(links):
                if contact_flags[f, c]:
                    residual = 1000 * (robot.world_pos(link, q) - ca.DM(pos[f, c]))
                    add(
                        opti.bounded(
                            -PROFILE["active_pad_box_mm_per_axis"],
                            residual,
                            PROFILE["active_pad_box_mm_per_axis"],
                        ),
                        f,
                        "active_pad_contact",
                    )
            if t:
                translation_delta = q[:3] - qtraj[t - 1, :3].T
                add(
                    opti.bounded(
                        -ROOT_SPEED_M_S * projector.worker_dt[f],
                        translation_delta,
                        ROOT_SPEED_M_S * projector.worker_dt[f],
                    ),
                    f,
                    "root_velocity",
                )
            if body_function is not None:
                add(body_function(q) >= 0, f, "body_collision", body_labels)
            for values, labels in hand_expressions(q, f):
                add(values >= 0, f, "hand_scene_collision", labels)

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
                    additional_solver_options=projector.worker_ipopt_options,
                    task_costs=task_costs,
                    wrist_tracking="phase-weighted Cartesian soft seed, squared Mink residual costs",
                    active_pad_constraint_mm_per_axis=PROFILE[
                        "active_pad_box_mm_per_axis"
                    ],
                    visual_policy=PROFILE,
                    independently_check_converged_windows=True,
                    source_dt_range_s=[float(dt.min()), float(dt.max())],
                    source_timestamps_resampled=False,
                    fk_error_max=max(errors),
                    windows=projector.window_status,
                    failed_window_diagnostics=failures,
                    object_reference="world contact coordinates; source object poses unchanged",
                    contact_frames=contact_definitions,
                    contact_semantics="native fitted thumb/index pads, source hold phases only",
                    collision_active_fields_per_frame=witnesses.active_fields,
                    all_source_fields_checked_after_every_window=True,
                    support_mesh_witness_halfspaces=len(witnesses.support_mesh.planes),
                    full_skin_verification_required=True,
                    body_proxy_constraints=body_collision_limit is not None,
                ),
                indent=2,
                default=str,
            )
        )
    if any(
        w["status"] not in ("solved", "feasible_iterate")
        and not w.get("retry_scheduled")
        for w in projector.window_status
    ):
        raise RuntimeError(
            "Official solver left failed/capped windows; refusing partial reference fallback"
        )
    qout = initial.copy()
    qout[:, :3] = result["root_pos"]
    qout[:, ids] = result["dof_pos"]
    if not np.isfinite(qout).all():
        raise RuntimeError("Nonfinite official solver output")
    return qout, projector.window_status
