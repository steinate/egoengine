"""Passive dynamic validation of a slider, a hinge or a free object, starting at rest."""

import sys, json, subprocess
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation, Slerp

E = ET.SubElement


def vec(v):
    return " ".join(f"{x:.9g}" for x in np.ravel(v))


def quat(r):
    return Rotation.from_matrix(r).as_quat()[[3, 0, 1, 2]]


def run(task, z, variant, mu, stage="full", record=None, camera=None, hinge=None):
    T = z["T"]
    b, e = int(z["b"]), int(z["e"])
    start, end = (0, len(T)) if stage == "full" else (b, e)
    xml = ET.Element("mujoco")
    E(xml, "compiler", angle="radian", inertiafromgeom="false")
    nsub = 12
    E(
        xml,
        "option",
        timestep=str(1 / (30 * nsub)),
        gravity="0 0 -9.81",
        iterations="60",
        cone="elliptic",
        integrator="implicitfast",
    )
    default = E(xml, "default")
    E(
        default,
        "geom",
        friction=f"{mu} .002 .0001",
        solimp=".92 .995 .001",
        solref=".01 1",
        condim="3",
    )
    asset = E(xml, "asset")
    world = E(xml, "worldbody")
    if record is not None:
        E(
            world,
            "camera",
            name="ego",
            pos=vec(camera[:3, 3]),
            quat=vec(quat(camera[:3, :3])),
            fovy=str(np.rad2deg(2 * np.arctan(20.25 / (2 * 14)))),
        )
        E(
            world,
            "light",
            directional="true",
            pos="0 -1 3",
            dir="0 .25 -1",
            diffuse=".85 .85 .85",
        )

    def mesh(body, name, v, group, contacts):
        E(asset, "mesh", name=name, vertex=vec(v))
        E(
            body,
            "geom",
            name=name,
            type="mesh",
            mesh=name,
            contype=str(group),
            conaffinity=str(contacts),
            rgba={1: ".19 .70 .60 1", 2: ".96 .69 .46 1", 4: ".44 .48 .55 1"}[group],
        )

    obj = E(
        world,
        "body",
        name="object",
        pos=vec(T[start, :3, 3]),
        quat=vec(quat(T[start, :3, :3])),
    )
    hulls = [v for k, v in z.items() if k.startswith("obj_")]
    allv = np.concatenate(hulls)
    span = np.ptp(allv, axis=0)
    center = (allv.max(0) + allv.min(0)) / 2
    # A handle and an empty volume can put the bounding-box midpoint outside the base.
    # Integrate signed tetrahedra in each disjoint convex piece for a volume-weighted COM.
    if task == "cup":
        moments = []
        volumes = []
        for vertices in hulls:
            hull = ConvexHull(vertices)
            facets = vertices[hull.simplices]
            ref = vertices.mean(0)
            vol = (
                np.abs(
                    np.einsum(
                        "ij,ij->i",
                        facets[:, 0] - ref,
                        np.cross(facets[:, 1] - ref, facets[:, 2] - ref),
                    )
                )
                / 6
            )
            volumes.extend(vol)
            moments.extend((facets.sum(1) + ref) / 4)
        center = np.average(moments, axis=0, weights=volumes)
    mass = {
        "drawer": 0.6,
        "knob": 0.055,
        "cup": float(z["mass"]) if "mass" in z else 0.1,
    }[task]
    if hinge is not None:
        mass = hinge["mass"]
    if task == "cup":
        E(obj, "freejoint")
    else:
        E(
            obj,
            "joint",
            name="passive",
            type="slide" if task == "drawer" else "hinge",
            axis=vec(z["axis"]),
            pos=vec(z["origin"]),
            frictionloss=(
                str(hinge["resistance"])
                if hinge is not None
                else (".9" if task == "drawer" else ".012")
            ),
            damping="1.5" if task == "drawer" else ".0015",
            solreffriction=".004 1",
            solimpfriction=".9999 .99999 .00001",
        )
    E(
        obj,
        "inertial",
        mass=str(mass),
        pos=vec(center),
        diaginertia=vec(np.maximum(1e-7, mass * (np.sum(span**2) - span**2) / 12)),
    )
    for i, v in enumerate(hulls):
        mesh(obj, f"o{i}", v, 1, 6)
    if "housing_pose" in z:
        pose = z["housing_pose"]
        housing = E(
            world,
            "body",
            name="housing",
            pos=vec(pose[:3, 3]),
            quat=vec(quat(pose[:3, :3])),
        )
        for name, vertices in z.items():
            if name.startswith("housing_piece_"):
                mesh(housing, name, vertices, 4, 3)
    if task == "cup" and stage == "full":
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
        m = z["rack_T"]
        rack = E(
            world, "body", name="rack", pos=vec(m[:3, 3]), quat=vec(quat(m[:3, :3]))
        )
        for k, v in z.items():
            if k.startswith("rack_") and k != "rack_T":
                mesh(rack, k, v, 4, 3)
    groups = (
        []
        if variant == "no_hand"
        else [k.split("_g_")[1] for k in z if k.startswith(variant + "_g_")]
    )
    t = np.arange(start, end)
    subtimes = np.arange((end - start - 1) * nsub + 1) / nsub + start
    ps = []
    qs = []
    for g in groups:
        bone = E(world, "body", name=g, mocap="true")
        pad = E(bone, "body", name=g + "_pad", gravcomp="1")
        E(
            pad,
            "inertial",
            mass=".012",
            pos="0 0 0",
            diaginertia=".000003 .000003 .000003",
        )
        for axis in np.eye(3):
            E(
                pad,
                "joint",
                type="slide",
                axis=vec(axis),
                stiffness="1000",
                damping="6.93",
            )
        mesh(pad, g, z[f"{variant}_g_{g}"], 2, 5)
        p = z[f"{variant}_pos_{g}"][start:end]
        ps.append(np.stack([np.interp(subtimes, t, u) for u in p.T], axis=1))
        qs.append(
            Slerp(t, Rotation.from_matrix(z[f"{variant}_rot_{g}"][start:end]))(
                subtimes
            ).as_quat()[:, [3, 0, 1, 2]]
        )
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    d = mj.MjData(m)
    if groups:
        ps = np.stack(ps, axis=1)
        qs = np.stack(qs, axis=1)
    path = []
    force = []
    hit = []
    supported = []
    errors = []
    angles = []
    peak = 0.0
    fmax = 0.0
    touch = False
    support = False
    if record is not None:
        render = mj.Renderer(m, height=360, width=640)
        writer = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "640x360",
                "-r",
                "30",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(record),
            ],
            stdin=subprocess.PIPE,
        )
    for i in range(len(subtimes)):
        if groups:
            d.mocap_pos[:] = ps[i]
            d.mocap_quat[:] = qs[i]
        mj.mj_step(m, d)
        contacts = 0.0
        for ci in range(d.ncon):
            c = d.contact[ci]
            gr = {int(m.geom_contype[c.geom1]), int(m.geom_contype[c.geom2])}
            if gr == {1, 2}:
                f = np.zeros(6)
                mj.mj_contactForce(m, d, ci, f)
                contacts += max(0.0, f[0])
                touch |= f[0] > 0.01
            if gr == {1, 4}:
                support = True
        peak = max(peak, contacts)
        fmax = max(fmax, contacts)
        if i % nsub == 0:
            if record is not None:
                render.update_scene(d, camera="ego")
                writer.stdin.write(render.render().tobytes())
            j = start + i // nsub
            if task == "cup":
                pos = d.qpos[:3]
                path.append(pos.copy().tolist())
                errors.append(1000 * np.linalg.norm(pos - T[j, :3, 3]))
                angles.append(
                    float(
                        np.rad2deg(
                            Rotation.from_matrix(
                                d.xmat[1].reshape(3, 3).T @ T[j, :3, :3]
                            ).magnitude()
                        )
                    )
                )
            else:
                path.append(float(d.qpos[0]))
            force.append(round(fmax, 3))
            hit.append(bool(touch))
            supported.append(bool(support))
            fmax = 0.0
            touch = False
            support = False
    if record is not None:
        render.close()
        writer.stdin.close()
        assert writer.wait() == 0
    out = dict(
        variant=variant,
        scope=stage,
        friction=mu,
        mass_kg=mass,
        start=start,
        end=end,
        normal_force_peak_N=round(peak, 2),
        trace=path,
        force=force,
        hand_contact=hit,
        support_contact=supported,
    )
    if task != "cup":
        scale = 1000 if task == "drawer" else 180 / np.pi
        target = (z["q"][start:end] - z["q"][start]) * scale
        actual = np.array(path) * scale
        tolerance = 10 if task == "drawer" else 8
        rmse = np.sqrt(np.mean((actual - target) ** 2))
        out.update(
            target=target.tolist(),
            trace=actual.tolist(),
            unit="mm" if task == "drawer" else "deg",
            requested=round(target[-1], 2),
            achieved=round(actual[-1], 2),
            rmse=round(rmse, 2),
            passed=bool(
                abs(actual[-1] - target[-1]) <= tolerance
                and rmse <= tolerance
                and any(hit[b - start : e - start])
            ),
        )
    else:
        s = slice(b - start, e - start)
        err = np.array(errors)[s]
        rot = np.array(angles)[s]
        h = np.array(hit)[s]
        out.update(
            target=T[start:end, :3, 3].tolist(),
            max_carry_error_mm=round(max(err), 2),
            max_carry_rotation_deg=round(max(rot), 2),
            contact_fraction=round(h.mean(), 3),
            object_rise_mm=round(
                (max(np.array(path)[s, 2]) - path[b - start][2]) * 1000, 2
            ),
            source_rise_mm=round((T[b:e, 2, 3].max() - T[b, 2, 3]) * 1000, 2),
            end_on_support=supported[-1],
            end_hand_contact=hit[-1],
            passed=bool(max(err) < 25 and max(rot) < 20 and h.mean() > 0.95),
            carry_err_mm=errors,
        )
    return out


if __name__ == "__main__":
    p = Path(sys.argv[1])
    task = p.name
    z = dict(np.load(p / "probe.npz"))
    rows = []
    for stage in (["carry", "full"] if task == "cup" else ["full"]):
        for variant, mu in [
            ("before", 0.65),
            ("after", 0.65),
            ("no_hand", 0.65),
            ("after", 0.45),
            ("after", 0.8),
        ]:
            r = run(task, z, variant, mu, stage)
            rows.append(r)
            print({k: v for k, v in r.items() if not isinstance(v, list)}, flush=True)
    (p / "passive.json").write_text(json.dumps(rows))
