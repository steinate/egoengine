"""Worker asset adapter for official Mink; no task- or episode-conditioned logic."""

import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import brentq
import mink, mujoco
from collision_limit import RecoveringCollisionLimit
from geometry import fk
from wrist_limit import PalmBendLimit, palm_axis
from motion_policy import CAMERA_GUARD_M, NEUTRAL_SHOULDER_DEGREES


def vector(x):
    return " ".join(f"{v:.12g}" for v in np.asarray(x).ravel())


def quat(r):
    return vector(Rotation.from_matrix(r).as_quat()[[3, 0, 1, 2]])


def ease(t):
    t = np.clip(t, 0, 1)
    return t**3 * (10 - 15 * t + 6 * t * t)


def body(parent, name, T):
    return ET.SubElement(
        parent, "body", name=name, pos=vector(T[:3, 3]), quat=quat(T[:3, :3])
    )


def rotation(axis, angle):
    return Rotation.from_rotvec(np.asarray(axis) * angle).as_matrix()


def build_model(rest, base, parents, names, world, pads, scene, rule, side="L"):
    ix = names.index
    u, e, w = [ix(side + "_" + s) for s in ("Upperarm", "Forearm", "Hand")]
    g = fk(base[None], parents, world)[0]
    xml = ET.Element("mujoco", model="worker_native_left_arm")
    ET.SubElement(xml, "compiler", angle="radian")
    defaults = ET.SubElement(xml, "default")
    ET.SubElement(defaults, "joint", damping="1", limited="true")
    ET.SubElement(defaults, "geom", density="800", contype="1", conaffinity="1")
    wb = ET.SubElement(xml, "worldbody")
    # Conservative chest capsule; native hand geometry is checked after solving.
    chest = g[ix("Spine02"), :3, 3]
    ET.SubElement(
        wb,
        "geom",
        name="torso",
        type="capsule",
        fromto=vector(np.r_[chest + [0, 0, -0.24], chest + [0, 0, -0.02]]),
        size=".105",
    )
    camera_body = ET.SubElement(
        wb,
        "body",
        name="camera_guard_body",
        mocap="true",
        pos=vector(scene["head_camera_position"]),
    )
    ET.SubElement(
        camera_body,
        "geom",
        name="camera_guard",
        type="sphere",
        size=str(CAMERA_GUARD_M),
    )
    lo, hi = np.asarray(scene["support_bounds"])
    ET.SubElement(
        wb,
        "geom",
        name="belt",
        type="box",
        pos=vector((lo + hi) / 2),
        size=vector((hi - lo) / 2),
    )
    clavicle = int(parents[u])
    p = body(wb, "torso_frame", g[parents[clavicle]])
    p = body(p, "clavicle", base[clavicle])
    ET.SubElement(
        p, "inertial", pos="0 0 0", mass=".01", diaginertia=".00001 .00001 .00001"
    )
    ET.SubElement(
        p,
        "joint",
        name="clavicle_protraction",
        type="hinge",
        axis=vector(
            g[clavicle, :3, :3].T @ np.array([0.0, 0.0, 1.0 if side == "L" else -1.0])
        ),
        range=vector(np.deg2rad(rule["clavicle_degrees"])),
    )
    # Parameterize about the same neutral, arms-down pose on both sides.
    # Clipping a rest-pose Euler conversion can put the mirrored arm on a
    # different branch before IK even starts.
    p = body(p, "upper", base[u])
    joint_names = ["clavicle_protraction"]
    limits = [
        *rule["shoulder_degrees"],
        rule["elbow_degrees"],
        rule["forearm_degrees"],
        *rule["wrist_degrees"],
    ]

    def joint(parent, name, axis, i):
        ET.SubElement(
            parent,
            "joint",
            name=name,
            type="hinge",
            axis=vector(axis),
            range=vector(np.deg2rad(limits[i])),
        )
        joint_names.append(name)

    # Semantic shoulder axes in the upright avatar frame. Raw asset XYZ axes
    # differ between mirrored arms and are not anatomical flex/abduct/twist.
    forward = world[:3, :3] @ np.array([0.0, -1.0, 0.0])
    right = g[ix("R_Upperarm"), :3, 3] - g[ix("L_Upperarm"), :3, 3]
    right[2] = 0
    right /= np.linalg.norm(right)
    down = g[e, :3, 3] - g[u, :3, 3]
    down /= np.linalg.norm(down)
    if np.dot(np.cross(right, down), forward) < 0:
        right = -right
    abduction = forward.copy()
    if np.dot(np.cross(abduction, down), g[u, :3, 3] - chest) < 0:
        abduction = -abduction
    shoulder_axes = [right, abduction, down]
    for i, axis in enumerate(shoulder_axes):
        axis = g[u, :3, :3].T @ axis
        joint(p, "shoulder_" + str(i), axis, i)
    ET.SubElement(
        p,
        "geom",
        name="upper_arm",
        type="capsule",
        fromto=vector(np.r_[np.zeros(3), rest[e, :3, 3]]),
        size=".034",
    )
    p = body(p, "elbow", rest[e])
    ET.SubElement(
        p, "inertial", pos="0 0 0", mass=".01", diaginertia=".00001 .00001 .00001"
    )
    forward = world[:3, :3] @ np.array([0.0, -1.0, 0.0])
    forearm_rotation = g[u, :3, :3] @ rest[e, :3, :3]
    derivative = forearm_rotation @ np.cross([1.0, 0.0, 0.0], rest[w, :3, 3])
    elbow_axis = [1.0 if derivative @ forward >= 0 else -1.0, 0.0, 0.0]
    # Policy bounds are measured between actual upper/forearm bones, not
    # a hinge coordinate that ignores the native bind-pose offset.
    upper_direction = rest[e, :3, 3] / np.linalg.norm(rest[e, :3, 3])
    lower_direction = rest[w, :3, 3] / np.linalg.norm(rest[w, :3, 3])

    def geometric_elbow(q):
        direction = rest[e, :3, :3] @ rotation(elbow_axis, q) @ lower_direction
        return np.arccos(np.clip(upper_direction @ direction, -1, 1))

    limits[3] = np.rad2deg(
        [
            brentq(lambda q: geometric_elbow(q) - np.deg2rad(bound), 0, np.pi)
            for bound in rule["elbow_degrees"]
        ]
    ).tolist()
    joint(p, "elbow_flex", elbow_axis, 3)
    p = body(p, "forearm", np.eye(4))
    axis = rest[w, :3, 3] / np.linalg.norm(rest[w, :3, 3])
    joint(p, "forearm_roll", axis, 4)
    ET.SubElement(
        p, "site", name="forearm_axis_tip", pos=vector(axis * 0.05), rgba="0 0 0 0"
    )
    ET.SubElement(
        p,
        "geom",
        name="forearm_geom",
        type="capsule",
        fromto=vector(np.r_[np.zeros(3), rest[w, :3, 3]]),
        size=".025",
    )
    p = body(p, "hand", rest[w])
    joint(p, "wrist_flex", [0, 0, 1], 5)
    joint(p, "wrist_dev", [1, 0, 0], 6)
    ET.SubElement(
        p,
        "site",
        name="palm_axis_tip",
        pos=vector(palm_axis(rest, parents, names, side) * 0.05),
        rgba="0 0 0 0",
    )
    ET.SubElement(p, "geom", name="wrist_geom", type="sphere", size=".025")
    ET.SubElement(p, "site", name="wrist", pos="0 0 0")
    for i, pt in enumerate(pads):
        ET.SubElement(p, "site", name="pad" + str(i), pos=vector(pt))
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    q0 = np.r_[0.0, np.deg2rad(NEUTRAL_SHOULDER_DEGREES), np.deg2rad([20, 0, 0, 0])]
    q0 = np.clip(q0, model.jnt_range[:, 0] + 1e-5, model.jnt_range[:, 1] - 1e-5)
    return model, q0, xml, joint_names


def tasks_for(model, rule, q0):
    pads = [
        mink.FrameTask(
            "pad" + str(i),
            "site",
            position_cost=rule["contact_cost"],
            orientation_cost=0.0,
        )
        for i in range(2)
    ]
    wrist = mink.FrameTask(
        "wrist",
        "site",
        position_cost=rule["wrist_position_cost"],
        orientation_cost=rule["wrist_orientation_cost"],
    )
    cost = np.full(model.nv, rule["posture_cost"])
    for name in ("wrist_flex", "wrist_dev"):
        cost[model.joint(name).dofadr[0]] = 2.0
    posture = mink.PostureTask(model, cost=cost)
    posture.set_target(q0)
    return pads, wrist, posture


def set_targets(pad_tasks, wrist_task, target, pad_local):
    wrist_task.set_target(mink.SE3.from_matrix(target))
    for task, pad in zip(pad_tasks, pad_local):
        task.set_target(mink.SE3.from_translation(target[:3, :3] @ pad + target[:3, 3]))


def broad_limits(model, rule):
    collision = RecoveringCollisionLimit(
        model,
        geom_pairs=[
            (["forearm_geom", "wrist_geom"], ["torso", "belt"]),
            (["upper_arm", "forearm_geom", "wrist_geom"], ["camera_guard"]),
        ],
        minimum_distance_from_collisions=rule["minimum_clearance_m"],
        collision_detection_distance=0.07,
    )
    if len(collision.geom_id_pairs) != 7:
        raise RuntimeError(
            "Expected seven active collision pairs; check geometry masks"
        )
    return [mink.ConfigurationLimit(model), collision, PalmBendLimit(model)]


def native_pose(config, base, parents, names, world, side="L"):
    x = base.copy()
    u, e, w = [names.index(side + "_" + s) for s in ("Upperarm", "Forearm", "Hand")]
    g = fk(x[None], parents, world)[0]
    for j, b in [
        (int(parents[u]), "clavicle"),
        (u, "upper"),
        (e, "forearm"),
        (w, "hand"),
    ]:
        T = config.get_transform_frame_to_world(b, "body").as_matrix()
        x[j, :3, :3] = g[parents[j], :3, :3].T @ T[:3, :3]
        g = fk(x[None], parents, world)[0]
    # Rotation-only arm export must preserve the original rest bone lengths.
    expected = config.get_transform_frame_to_world("hand", "body").translation()
    if np.linalg.norm(g[w, :3, 3] - expected) > 1e-6:
        raise RuntimeError("Native rig/MuJoCo FK mismatch")
    return x


def distribute_forearm_roll(pose, rest, parents, names, side, roll):
    """Set twist-helper WORLD fractions, accounting for inherited parent roll.

    Forearm already includes the full pronation rotation. Its twist children
    must cancel the inherited amount before applying their own position-based
    fraction. Adding half a turn locally would incorrectly produce 1.5x roll.
    Hand is a sibling of the helper chain, and its solved transform is unchanged.
    """
    forearm, hand = [names.index(side + "_" + s) for s in ("Forearm", "Hand")]
    vector = rest[hand, :3, 3]
    length = np.linalg.norm(vector)
    axis = vector / length
    relative = {forearm: np.eye(4)}
    rotations = {forearm: rotation(axis, roll)}
    for suffix in ("ForearmTwist01", "ForearmTwist02"):
        j = names.index(side + "_" + suffix)
        parent = int(parents[j])
        relative[j] = relative[parent] @ rest[j]
        fraction = np.clip(relative[j][:3, 3] @ axis / length, 0, 1)
        rotations[j] = rotation(axis, fraction * roll) @ relative[j][:3, :3]
        pose[j, :3, :3] = rotations[parent].T @ rotations[j]
    return pose
