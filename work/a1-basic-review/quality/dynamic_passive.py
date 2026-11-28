"""Passive free-object test with velocity-aware, force-limited 6-DOF finger proxies.
Only the hand is actuated. Gravity, fixtures, friction and hand contacts drive the object.
"""

import json, sys, os
from pathlib import Path
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation, Slerp

E = ET.SubElement


def vec(x):
    return " ".join(f"{v:.9g}" for v in np.ravel(x))


def quat(r):
    return Rotation.from_matrix(r).as_quat()[[3, 0, 1, 2]]


def clamp(v, m):
    return v / np.maximum(1, np.linalg.norm(v, axis=1, keepdims=True) / m)


def simulate(z, mu=0.65, variant="after", stage="full", record=False, mechanism=None, inspect_geometry=None, payload=None, sample_callback=None):
    T = z["T"]
    b, e = int(z["b"]), int(z["e"])
    start, end = (0, len(T)) if stage == "full" else (b, e)
    xml = ET.Element("mujoco")
    E(xml, "compiler", inertiafromgeom="false")
    asset = E(xml, "asset")
    sub = 24
    dt = 1 / (30 * sub)
    opt = E(
        xml,
        "option",
        timestep=str(dt),
        gravity="0 0 -9.81",
        iterations="60",
        cone="elliptic",
        integrator="implicitfast",
    )
    E(opt, "flag", multiccd="enable")
    default = E(xml, "default")
    E(
        default,
        "geom",
        friction=f"{mu} .002 .0001",
        condim="3",
        solimp=".92 .995 .001",
        solref=".004 1",
    )
    world = E(xml, "worldbody")

    def mesh(body, name, v, group, compat):
        E(asset, "mesh", name=name, vertex=vec(v))
        contact = {}
        if group == 2 and "soft_finger_torsion_m" in z:
            # Optional soft-skin surface patch. Leave scene/object contacts and
            # all legacy probes unchanged. See MuJoCo computation: condim=4.
            torsion = float(z["soft_finger_torsion_m"])
            if not 0 < torsion <= .01:
                raise ValueError("invalid soft-finger torsional length")
            # Explicit priority prevents the object's unused default torsional
            # coefficient from overriding the requested soft-pad coefficient.
            contact = dict(condim="4", friction=f"{mu} {torsion} .0001", priority="1")
        E(
            body,
            "geom",
            name=name,
            type="mesh",
            mesh=name,
            contype=str(group),
            conaffinity=str(compat),
            **contact,
        )

    obj = E(
        world,
        "body",
        name="object",
        pos=vec(T[start, :3, 3]),
        quat=vec(quat(T[start, :3, :3])),
    )
    if mechanism is None:
        E(obj, "freejoint")
    elif mechanism in ("drawer", "knob"):
        E(
            obj,
            "joint",
            name="passive",
            type="slide" if mechanism == "drawer" else "hinge",
            axis=vec(z["axis"]),
            pos=vec(z["origin"]),
            frictionloss=".9" if mechanism == "drawer" else ".012",
            damping="1.5" if mechanism == "drawer" else ".0015",
            solreffriction=".004 1",
            solimpfriction=".9999 .99999 .00001",
        )
    else:
        raise ValueError("unknown mechanism")
    verts = [v for k, v in z.items() if k.startswith("obj_")]
    mass = {"drawer": 0.6, "knob": 0.055}.get(mechanism, float(z.get("mass", 0.1)))
    moments = []
    vols = []
    for i, v in enumerate(verts):
        v = v.astype(float)
        fac = v[ConvexHull(v).simplices]
        ref = v.mean(0)
        vol = (
            np.abs(
                np.einsum(
                    "ij,ij->i",
                    fac[:, 0] - ref,
                    np.cross(fac[:, 1] - ref, fac[:, 2] - ref),
                )
            )
            / 6
        )
        vols.extend(vol)
        moments.extend((fac.sum(1) + ref) / 4)
        mesh(obj, "o" + str(i), v, 1, 6)
    center = np.average(moments, axis=0, weights=vols)
    span = np.ptp(np.concatenate(verts), axis=0)
    E(
        obj,
        "inertial",
        mass=str(mass),
        pos=vec(center),
        diaginertia=vec(np.maximum(1e-7, mass * ((span**2).sum() - span**2) / 12)),
    )
    if stage == "full":
        if "table_corners" in z:
            c = z["table_corners"]
            # Input episodes use both cyclic and row-major corner order.
            # Choose the two adjacent edges at corner zero by perpendicularity.
            edges = c[1:] - c[0]
            lengths = np.linalg.norm(edges, axis=1)
            if np.any(lengths < 1e-6):
                raise ValueError("Degenerate table corners")
            directions = edges / lengths[:, None]
            pairs = ((0, 1), (0, 2), (1, 2))
            i, j = min(pairs, key=lambda pair: abs(directions[pair[0]] @ directions[pair[1]]))
            ax = directions[i]
            up = np.cross(ax, directions[j])
            up /= np.linalg.norm(up)
            if up[2] < 0:
                up = -up
            ay = np.cross(up, ax)
            size = np.ptp(c @ np.stack([ax, ay], axis=1), axis=0) / 2
            E(
                world,
                "geom",
                name="table",
                type="box",
                size=vec([*size, 0.02]),
                pos=vec(c.mean(0) - 0.02 * up),
                quat=vec(quat(np.stack([ax, ay, up], axis=1))),
                contype="4",
                conaffinity="3",
            )
        elif "table" in z:
            E(
                world,
                "geom",
                name="table",
                type="plane",
                size="3 3 .02",
                pos=vec([0, 0, z["table"]]),
                contype="4",
                conaffinity="3",
            )
        if "housing_pose" in z:
            H = z["housing_pose"]
            housing = E(
                world,
                "body",
                name="housing",
                pos=vec(H[:3, 3]),
                quat=vec(quat(H[:3, :3])),
            )
            for k in z:
                if k.startswith("housing_piece_"):
                    mesh(housing, k, z[k], 4, 3)
        if "rack_T" in z:
            R = z["rack_T"]
            rack = E(
                world, "body", name="rack", pos=vec(R[:3, 3]), quat=vec(quat(R[:3, :3]))
            )
            for k in z:
                if k.startswith("rack_") and k != "rack_T":
                    mesh(rack, k, z[k], 4, 3)
    bones = [k.split("_g_")[1] for k in z if k.startswith(variant + "_g_")]
    times = np.arange(start, end)
    grid = np.arange((end - start - 1) * sub + 1) / sub + start
    feedforward = []
    pp = []
    rr = []
    for g in bones:
        pos = z[f"{variant}_pos_{g}"][start:end]
        R = z[f"{variant}_rot_{g}"][start:end]
        body = E(
            world, "body", name=g, pos=vec(pos[0]), quat=vec(quat(R[0])), gravcomp="1"
        )
        E(body, "freejoint")
        v = z[f"{variant}_g_{g}"]
        vspan = np.ptp(v, axis=0)
        E(
            body,
            "inertial",
            mass=".04",
            pos="0 0 0",
            diaginertia=vec(
                np.maximum(5e-6, 0.04 * ((vspan**2).sum() - vspan**2) / 12)
            ),
        )
        mesh(body, g, v, 2, 5)
        if "preload_" + g in z:
            commanded = z["preload_" + g][start:end]
            feedforward.append(np.stack([np.interp(grid,times,c) for c in commanded.T],1))
        elif any(key.startswith("preload_") for key in z):
            feedforward.append(np.zeros((len(grid),3)))
        pp.append(np.stack([np.interp(grid, times, c) for c in pos.T], 1))
        rr.append(Slerp(times, Rotation.from_matrix(R))(grid).as_matrix())
    if payload is not None:
        payload.add_bodies(world, mesh)
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    d = mj.MjData(model)
    if mechanism is None and "initial_object_twist" in z:
        # Free-joint linear velocity is world-aligned and angular velocity is body-local.
        # This only initializes an already airborne segment. No forces are applied to the object.
        velocity = np.asarray(z["initial_object_twist"], dtype=float)
        if velocity.shape != (6,) or not np.isfinite(velocity).all():
            raise ValueError("invalid initial object velocity")
        d.qvel[:6] = velocity
    if payload is not None:
        payload.initialize_velocity(model, d)
    mj.mj_forward(model, d)
    if inspect_geometry is not None:
        return inspect_geometry(model, d, bones, z, variant, start, end)
    ids = np.array([model.body(g).id for g in bones], dtype=int)
    if len(ids):
        p = np.stack(pp, axis=1)
        r = np.stack(rr, axis=1)
        v = np.gradient(p, dt, axis=0)
        dr = r[1:] @ r[:-1].transpose(0, 1, 3, 2)
        omega = (
            Rotation.from_matrix(dr.reshape(-1, 3, 3))
            .as_rotvec()
            .reshape(len(grid) - 1, len(bones), 3)
            / dt
        )
        omega = np.concatenate([omega, omega[-1:]])
        va = model.jnt_dofadr[model.body_jntadr[ids]]
        linear = va[:, None] + np.arange(3)
        angular = linear + 3
    pressure = np.stack(feedforward, axis=1) if feedforward else None
    object_id = model.body("object").id
    displacement = []
    quats = []
    poses = []
    angles = []
    hit = []
    peak = 0.0
    touch = False
    support_names = set()
    hand_at_end = False
    for i in range(len(grid)):
        if len(ids):
            R = d.xmat[ids].reshape(-1, 3, 3)
            dR = r[i] @ R.transpose(0, 2, 1)
            ang = Rotation.from_matrix(dR).as_rotvec()
            # MuJoCo free-joint linear velocity is world-aligned; angular velocity is body-local.
            vel = d.qvel[linear]
            w = (R @ d.qvel[angular][..., None])[..., 0]
            force = 1000 * (p[i] - d.xpos[ids]) + 9 * (v[i] - vel)
            if pressure is not None:
                force += pressure[i]
            force = clamp(force, 8)
            inertia = model.body_inertia[ids].min(1)[:, None]
            torque = clamp(
                (0.35 * ang + (0.003 + 0.35 * dt) * (omega[i] - w))
                / (1 + dt * (0.003 + 0.35 * dt) / inertia),
                0.22,
            )
            d.xfrc_applied[ids, :3] = force
            d.xfrc_applied[ids, 3:] = torque
        if not i % sub:
            if sample_callback is not None:
                sample_callback(model, d, start + i // sub)
            if payload is not None:
                payload.sample(model, d, start + i // sub)
            poses.append(d.xpos[object_id].copy())
            q = d.xquat[object_id]
            if mechanism:
                displacement.append(float(d.qpos[0]))
            quats.append(q[[1, 2, 3, 0]].copy())
            j = start + i // sub
            angles.append(
                float(
                    (
                        Rotation.from_quat(q[[1, 2, 3, 0]]).inv()
                        * Rotation.from_matrix(T[j, :3, :3])
                    ).magnitude()
                    * 180
                    / np.pi
                )
            )
        for cidx in range(d.ncon):
            con = d.contact[cidx]
            gr = {model.geom_contype[con.geom1], model.geom_contype[con.geom2]}
            if gr == {1, 2}:
                ff = np.zeros(6)
                mj.mj_contactForce(model, d, cidx, ff)
                peak = max(peak, ff[0])
                touch |= ff[0] > 0.01
                if i == len(grid) - 1 and ff[0] > 0.01:
                    hand_at_end = True
            if i == len(grid) - 1 and gr == {1, 4}:
                ff = np.zeros(6)
                mj.mj_contactForce(model, d, cidx, ff)
                if ff[0] > 0.01:
                    fixture = (
                        con.geom1 if model.geom_contype[con.geom1] == 4 else con.geom2
                    )
                    support_names.add(model.geom(fixture).name)
        if not i % sub:
            hit.append(touch)
            touch = False
        if i + 1 < len(grid):
            mj.mj_step(model, d)
            # mj_step integrates qpos after its contact solve. Synchronize transforms
            # and contacts with the new qpos before sampling or computing feedback.
            mj.mj_forward(model, d)
    sl = slice(b - start, e - start)
    xyz = np.array(poses)[sl]
    source = T[b:e, :3, 3]
    err = np.linalg.norm(xyz - source, axis=1) * 1000
    angle = np.array(angles)[sl]
    coverage = np.mean(np.array(hit)[sl])
    out = dict(
        passed=bool(err.max() < 25 and angle.max() < 20 and coverage > 0.95),
        max_carry_error_mm=round(float(err.max()), 2),
        max_carry_rotation_deg=round(float(angle.max()), 2),
        contact_fraction=round(float(coverage), 3),
        object_rise_mm=round(float((xyz[:, 2].max() - xyz[0, 2]) * 1000), 2),
        end_on_support=bool(support_names),
        end_support_names=sorted(support_names),
        end_hand_contact=hand_at_end,
        end_position_error_mm=round(
            float(np.linalg.norm(poses[-1] - T[end - 1, :3, 3]) * 1000), 2
        ),
        end_rotation_error_deg=round(angles[-1], 2),
        peak_normal_per_contact_N=round(float(peak), 2),
    )

    if mechanism:
        scale = 1000 if mechanism == "drawer" else 180 / np.pi
        desired = (z["q"][start:end] - z["q"][start]) * scale
        actual = np.array(displacement) * scale
        tol = 10 if mechanism == "drawer" else 8
        rmse = np.sqrt(np.mean((actual - desired) ** 2))
        # Tracking jitter while the object rests is excluded. Count contact in the
        # frame interval ending at each sustained motion sample.
        signal = np.abs(np.diff(desired, prepend=desired[0])) > 0.25
        signal[: b - start] = False
        signal[e - start :] = False
        near = (
            np.convolve(np.array(hit).astype(int), np.ones(3, dtype=int), mode="same")
            > 0
        )
        load_coverage = float(near[signal].mean()) if signal.any() else 0.0
        out.update(
            moving_contact_fraction=round(load_coverage, 3),
            moving_frames=int(signal.sum()),
            first_moving_frame=(
                int(np.flatnonzero(signal)[0] + start) if signal.any() else None
            ),
            first_force_frame=(
                int(np.flatnonzero(hit)[0] + start) if np.any(hit) else None
            ),
        )
        out.update(
            unit="mm" if mechanism == "drawer" else "deg",
            achieved=round(float(actual[-1]), 2),
            requested=round(float(desired[-1]), 2),
            rmse=round(float(rmse), 2),
            passed=bool(
                abs(actual[-1] - desired[-1]) <= tol
                and rmse <= tol
                and np.any(np.array(hit)[sl])
            ),
        )
    if record:
        out.update(
            xyz=np.array(poses), rot=Rotation.from_quat(np.array(quats)).as_matrix()
        )
    return out


def score(p):
    z = dict(np.load(p))
    return dict(id=p.stem, **simulate(z, stage=os.environ.get("TEST_STAGE", "full")))


if __name__ == "__main__":
    ds = Path(sys.argv[1])
    out = []
    with ProcessPoolExecutor(max_workers=5) as pool:
        for r in pool.map(score, sorted(ds.glob("*.npz"))):
            out.append(r)
            print(r, flush=True)
    (ds / ("dynamic-" + os.getenv("TEST_STAGE", "full") + ".json")).write_text(
        json.dumps(out)
    )
