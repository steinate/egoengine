"""Standalone fixed-base passive-hinge probe, with no object actuator or external object torque."""

import sys, json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation, Slerp


def numbers(a):
    return " ".join(f"{x:.8g}" for x in np.asarray(a).ravel())


def test(z, version, mode, drag, stiffness=None):
    ref = z["angle"]
    T = len(ref)
    mass = 0.18
    xml = ET.Element("mujoco")
    ET.SubElement(xml, "compiler", angle="radian", inertiafromgeom="false")
    ET.SubElement(
        xml,
        "option",
        timestep=str(1 / 240),
        gravity=numbers(z["gravity"]),
        integrator="implicitfast",
        iterations="60",
    )
    default = ET.SubElement(xml, "default")
    ET.SubElement(
        default, "geom", friction=".6 .005 .0001", solref=".013 1", solimp=".9 .99 .001"
    )
    asset = ET.SubElement(xml, "asset")
    world = ET.SubElement(xml, "worldbody")
    b = ET.SubElement(world, "body", name="lid")
    ET.SubElement(
        b,
        "joint",
        name="hinge",
        type="hinge",
        axis="1 0 0",
        limited="true",
        range=numbers([-ref[0], np.pi * 0.85 - ref[0]]),
        frictionloss=str(drag),
        solreffriction=".004 1",
        solimpfriction=".9999 .99999 .00001",
        damping=".012",
    )
    ET.SubElement(
        b,
        "inertial",
        mass=str(mass),
        pos="0 .115 0",
        diaginertia=numbers(
            mass * np.array([0.23**2, 0.341**2, 0.23**2 + 0.341**2]) / 12
        ),
    )

    def mesh(body, name, v, hand):
        ET.SubElement(asset, "mesh", name=name, vertex=numbers(v))
        ET.SubElement(
            body,
            "geom",
            name=name,
            mesh=name,
            type="mesh",
            contype="2" if hand else "1",
            conaffinity="1" if hand else "2",
        )

    for k in z.files:
        if k.startswith("tile_"):
            mesh(b, k, z[k], False)
    groups = [
        str(g)
        for g in z["groups"]
        if mode != "no_hand" and not (mode == "thumb_off" and "Thumb" in g)
    ]
    seconds = np.arange(T)
    ts = np.arange((T - 1) * 8 + 1) / 8
    xyz = []
    quat = []
    for g in groups:
        b = ET.SubElement(world, "body", name=g, mocap="true")
        if stiffness is not None:
            b = ET.SubElement(b, "body", name=g + "_pad", gravcomp="1")
            mass_pad = 0.012
            ET.SubElement(
                b,
                "inertial",
                mass=str(mass_pad),
                pos="0 0 0",
                diaginertia=".000003 .000003 .000003",
            )
            for axis in np.eye(3):
                ET.SubElement(
                    b,
                    "joint",
                    type="slide",
                    axis=numbers(axis),
                    stiffness=str(stiffness),
                    damping=str(2 * np.sqrt(stiffness * mass_pad)),
                )
        mesh(b, g, z[version + "_shape_" + g], True)
        p = z[version + "_pos_" + g]
        xyz.append(
            np.stack([np.interp(ts, seconds, p[:, j]) for j in range(3)], axis=-1)
        )
        quat.append(
            Slerp(seconds, Rotation.from_matrix(z[version + "_rot_" + g]))(
                ts
            ).as_quat()[:, [3, 0, 1, 2]]
        )
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    d = mj.MjData(model)
    q = []
    force = []
    thumb_force = []
    cnt = []
    pad_travel = 0.0
    interval_force = 0.0
    interval_thumb = 0.0
    if groups:
        xyz = np.stack(xyz, axis=1)
        quat = np.stack(quat, axis=1)
    for i in range(len(ts)):
        if groups:
            d.mocap_pos[:] = xyz[i]
            d.mocap_quat[:] = quat[i]
        mj.mj_step(model, d)
        if stiffness is not None and groups:
            pad_travel = max(
                pad_travel,
                float(np.linalg.norm(d.qpos[1:].reshape(-1, 3), axis=1).max()),
            )
        if d.ncon:
            tot = 0
            thumb = 0
            for c in range(d.ncon):
                contact = d.contact[c]
                f = np.zeros(6)
                mj.mj_contactForce(model, d, c, f)
                tot += float(f[0])
                if any(
                    "Thumb" in (model.geom(g).name or "")
                    for g in [contact.geom1, contact.geom2]
                ):
                    thumb += float(f[0])
            interval_force = max(interval_force, tot)
            interval_thumb = max(interval_thumb, thumb)
        if i % 8 == 0:
            q.append(float(d.qpos[0] + ref[0]))
            cnt.append(d.ncon)
            force.append(interval_force)
            thumb_force.append(interval_thumb)
            interval_force = 0.0
            interval_thumb = 0.0
    q = np.rad2deg(q)
    goal = np.rad2deg(ref)
    return dict(
        pad_stiffness_N_per_m=stiffness,
        peak_pad_displacement_mm=round(pad_travel * 1000, 2),
        variant=version,
        condition=mode,
        hinge_friction_Nm=drag,
        final_deg=round(q[-1], 2),
        mean_abs_error_deg=round(np.abs(q - goal).mean(), 3),
        final_error_deg=round(q[-1] - goal[-1], 2),
        peak_normal_N=round(max(force), 2),
        thumb_peak_normal_N=round(max(thumb_force), 2),
        angle_deg=np.round(q, 3).tolist(),
    )


if __name__ == "__main__":
    z = np.load(sys.argv[1])
    rows = []
    for drag, stiffness in [
        (0.18, None),
        (0.22, None),
        (0.30, None),
        (0.22, 500),
        (0.22, 1000),
        (0.22, 2000),
    ]:
        for version, mode in [
            ("new", "no_hand"),
            ("previous", "whole"),
            ("new", "thumb_off"),
            ("new", "whole"),
        ]:
            r = test(z, version, mode, drag, stiffness)
            print({k: v for k, v in r.items() if k != "angle_deg"}, flush=True)
            rows.append(r)
    Path(sys.argv[2]).write_text(
        json.dumps(
            dict(
                model="fixed base; passive single hinge; prescribed hand-segment poses; convex skin patches; no object motor",
                mass_kg=0.18,
                contact_mu=0.6,
                damping_Nms=0.012,
                hz=240,
                reference_deg=np.rad2deg(z["angle"]).tolist(),
                trials=rows,
            ),
            indent=2,
        )
    )
