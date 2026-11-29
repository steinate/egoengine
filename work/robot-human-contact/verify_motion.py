"""Independent full-frame native-skin checks; never treats proxy IK as acceptance."""

from visual_policy import PROFILE
from wrist_limit import native_angles, PALM_BEND_DEGREES
from native_joint_review import review as review_native_joints
from joint_policy import POLICY_SHA256

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from geometry import Skin, field_data, fk, hits
from support_witness import CONTACT_TOLERANCE_M, crossing_depth


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(run, contacts, folder):
    record = json.loads((contacts / "contacts.json").read_text())
    job = record["job"]
    source = np.load(job["trajectory"])
    report = json.loads((folder / "config.json").read_text())
    support_trees = []
    if report.get("support_cache"):
        import open3d as o3d
        import trimesh
        from surface_cache import mesh_scene

        supports = json.loads(Path(report["support_cache"]).read_text())
        assert supports["source_contacts_sha256"] == sha(contacts / "contacts.json")
        for s in supports["supports"]:
            assert sha(s["mesh"]) == s["mesh_sha256"]
            tri = np.load(s["mesh"])["tri"]
            mesh = trimesh.Trimesh(
                vertices=tri.reshape(-1, 3),
                faces=np.arange(len(tri) * 3).reshape(-1, 3),
                process=True,
            )
            support_trees.append((mesh_scene(tri), bool(mesh.is_watertight)))
    worker = np.load(folder / "worker.npz")
    rig = np.load(run / "human41/output/worker-mocap-prior.npz")
    assert sha(job["trajectory"]) == record["source_trajectory_sha256"]
    assert sha(job["robot_replay"]) == record["source_robot_replay_sha256"]
    assert sha(folder / "worker.npz") == report["worker_sha256"]
    assert np.array_equal(worker["time"], source["published_timestamp_s"])
    assert np.array_equal(worker["source_frame"], source["frame_index"])
    original = np.load(job["official_camera"])
    camera = np.load(folder / "ego/extrinsics.npz")
    assert set(original.files) == set(camera.files)
    assert all(np.array_equal(original[k], camera[k]) for k in original.files)
    rigid_bones = (
        np.flatnonzero(rig["parents"] >= 0)
        if report.get("whole_body")
        else np.arange(len(rig["parents"]))
    )
    assert np.allclose(
        worker["local"][..., :3, 3][:, rigid_bones],
        rig["rest"][rigid_bones, :3, 3],
        atol=1e-6,
    )
    G = fk(worker["local"], rig["parents"], worker["world_transform"])
    assert (
        report["rule"]["joint_policy_sha256"] == POLICY_SHA256
    ), "Joint policy mismatch"
    native_limits = review_native_joints(
        worker["local"],
        G,
        rig,
        {
            s: Skin(run / "a1-slender-grip" / ("skin-" + s + ".npz"), rig, s)
            for s in "LR"
        },
        {event["side"] for event in record["events"]},
    )
    fields = [(p, *field_data(p)) for p in job["fields"]]
    rows = []
    for side in "LR":
        skin = Skin(run / "a1-slender-grip" / ("skin-" + side + ".npz"), rig, side)
        edges = np.unique(
            np.sort(
                np.concatenate(
                    [
                        skin.triangles[:, [0, 1]],
                        skin.triangles[:, [1, 2]],
                        skin.triangles[:, [2, 0]],
                    ]
                ),
                axis=1,
            ),
            axis=0,
        )
        previous_xyz = None
        events = []
        for i, event in enumerate(record["events"]):
            if event["side"] != side:
                continue
            human = np.asarray(
                report["selected_grasps"][i].get(
                    "human_anchors_object_local_m", event["anchors_object_local_m"]
                )
            )
            robot = np.asarray(event["anchors_object_local_m"])
            radius = min(0.02, 0.35 * np.linalg.norm(robot[1] - robot[0]))
            error = min(
                np.linalg.norm(human - robot, axis=1).max(),
                np.linalg.norm(human - robot[::-1], axis=1).max(),
            )
            assert (
                error <= radius + 0.003
            ), "Human contact left the source robot grasp region"
            events.append(dict(event, anchors_object_local_m=human))
        for f in range(len(G)):
            v = skin.points(G[f])
            xyz = v * 0.001
            cross = sum(
                hits(v[a], v[b])
                for i, a in enumerate(skin.faces)
                for b in skin.faces[i + 1 :]
            )
            depth = 0.0
            support_depth = 0.0
            support_crossings = 0
            open_crossing_depth = 0.0
            gap = None
            for path, T, sdf in fields:
                if len(T) != len(G):
                    raise ValueError(
                        "Object field timeline does not match source frames: "
                        + str(path)
                    )
                q = (v - T[f, :3, 3] * 1000) @ T[f, :3, :3]
                depth = max(depth, -float(sdf(q).min()))
                active = [
                    e
                    for e in events
                    if e["field"] == path
                    and e["contact_start"] <= f < e["end_exclusive"]
                ]
                if active:
                    # Either thumb/index assignment is allowed; correspondence was solved jointly.
                    A = np.asarray(active[0]["anchors_object_local_m"]) * 1000
                    D = np.array(
                        [
                            [
                                np.sort(np.linalg.norm(q[ids] - a, axis=1))[:8].mean()
                                for a in A
                            ]
                            for ids in skin.tip[:2]
                        ]
                    )
                    gap = float(min(max(D[0, 0], D[1, 1]), max(D[0, 1], D[1, 0])))
            if support_trees:
                for tree, closed in support_trees:
                    if closed:
                        sd = tree.compute_signed_distance(
                            o3d.core.Tensor(xyz.astype("f")), nthreads=1, nsamples=3
                        ).numpy()
                        support_depth = max(support_depth, -float(sd.min()) * 1000)
                    else:
                        # Signed inside/outside is undefined for open meshes.
                        # Check surface intersections and swept vertices instead.
                        starts, ends = xyz[edges[:, 0]], xyz[edges[:, 1]]
                        if previous_xyz is not None:
                            starts = np.concatenate([starts, previous_xyz])
                            ends = np.concatenate([ends, xyz])
                        delta = ends - starts
                        length = np.linalg.norm(delta, axis=1)
                        use = length > 0.0002
                        cast = tree.cast_rays(
                            o3d.core.Tensor(np.c_[starts[use], delta[use]].astype("f")),
                            nthreads=1,
                        )
                        t = cast["t_hit"].numpy()
                        crossing = (t * length[use] > 0.0001) & (
                            (1 - t) * length[use] > 0.0001
                        )
                        support_crossings += int(crossing.sum())
                        if crossing.any():
                            ids = np.flatnonzero(use)[crossing]
                            reference = np.repeat(
                                np.median(xyz, axis=0)[None], len(ids), 0
                            )
                            swept = ids >= len(edges)
                            reference[swept] = starts[ids[swept]]
                            depth_at_crossing = crossing_depth(
                                starts[ids],
                                ends[ids],
                                t[crossing],
                                cast["primitive_normals"].numpy()[crossing],
                                reference,
                            )
                            open_crossing_depth = max(
                                open_crossing_depth,
                                float(depth_at_crossing.max()) * 1000,
                            )
            else:
                for support in record["supports"]:
                    lo, hi = np.asarray(support["bounds"])
                    d = np.abs(xyz - (lo + hi) / 2) - (hi - lo) / 2
                    sd = np.linalg.norm(d.clip(0), axis=1) + np.minimum(d.max(1), 0)
                    support_depth = max(support_depth, -float(sd.min()) * 1000)
            rows.append(
                dict(
                    side=side,
                    frame=f,
                    crossings=cross,
                    object_depth_mm=depth,
                    support_depth_mm=support_depth,
                    support_surface_crossings=support_crossings,
                    open_support_local_crossing_depth_mm=open_crossing_depth,
                    contact_gap_mm=gap,
                )
            )
            previous_xyz = xyz
    failures = [
        r
        for r in rows
        if r["crossings"]
        or r["object_depth_mm"] > PROFILE["penetration_review_mm"]
        or r["support_depth_mm"] > PROFILE["penetration_review_mm"]
        or r["open_support_local_crossing_depth_mm"] > CONTACT_TOLERANCE_M * 1000
        or (
            r["contact_gap_mm"] is not None
            and r["contact_gap_mm"] > PROFILE["active_pad_error_mm"]
        )
    ]
    arm_ok = all(
        r["joint_limits_satisfied"]
        and r["proxy_clearance_min_mm"] >= -1
        and r["joint_speed_peak_deg_s"]
        <= report["rule"]["joint_velocity_degrees_s"] + 0.1
        for r in report["arms"].values()
    )
    # The wrist seed is not human ground truth. Judge actual fingertip contacts
    # and skin penetration above; retain wrist tracking errors as diagnostics.
    if report.get("whole_body"):
        arm_ok = (
            arm_ok
            and report["shared_root_speed_peak_m_s"]
            <= report.get("shared_root_velocity_limit_m_s_per_axis", 0.12) * np.sqrt(3)
            + 0.001
        )
    names = [s.split("/")[-1] for s in rig["names"]]
    wrist_metrics = {}
    for side in "LR":
        angles = native_angles(G, names, side)
        wrist_metrics[side] = dict(
            max_bend_deg=float(angles.max()),
            limit_deg=PALM_BEND_DEGREES,
            failed_frames=np.flatnonzero(angles > PALM_BEND_DEGREES + 0.1).tolist(),
        )
    arm_ok = (
        arm_ok
        and native_limits["passed"]
        and all(not v["failed_frames"] for v in wrist_metrics.values())
    )
    result = dict(
        native_joint_limits=native_limits,
        native_wrist_metrics=wrist_metrics,
        schema="native-geometry-review/4",
        visual_policy=PROFILE,
        contact_tolerance_mm=CONTACT_TOLERANCE_M * 1000,
        strict_zero_support_surface_crossings=all(
            r["support_surface_crossings"] == 0 for r in rows
        ),
        max_open_support_local_crossing_depth_mm=max(
            r["open_support_local_crossing_depth_mm"] for r in rows
        ),
        status=(
            "geometry_pass_visual_pending"
            if not failures and arm_ok
            else "geometry_failed"
        ),
        arm_checks_pass=bool(arm_ok),
        arm_metrics=report["arms"],
        worker_sha256=sha(folder / "worker.npz"),
        verifier_sha256=sha(__file__),
        source_hashes_unchanged=True,
        official_camera_exact=True,
        time_exact=True,
        bone_lengths_preserved=True,
        full_frame_rows=len(rows),
        max_object_depth_mm=max(r["object_depth_mm"] for r in rows),
        max_support_depth_mm=max(r["support_depth_mm"] for r in rows),
        crossing_frames=sum(r["crossings"] > 0 for r in rows),
        support_surface_crossing_frames=sum(
            r["support_surface_crossings"] > 0 for r in rows
        ),
        open_support_meshes=sum(not closed for _, closed in support_trees),
        failed_rows=failures,
        limitations=[
            "No dynamic force test",
            "Open support depth is an oriented local crossing-plane measure, not a volumetric signed distance",
            "Arm/torso checks currently use collision proxies",
            "Visual review still required",
        ],
    )
    (folder / "verification.json").write_text(json.dumps(result, indent=2))
    print(
        folder.name,
        result["status"],
        {
            k: v
            for k, v in result.items()
            if k.startswith("max_") or k == "crossing_frames"
        },
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    for name in ["run", "contacts", "motion"]:
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    for folder in sorted(a.motion.iterdir()):
        if (folder / "worker.npz").exists():
            try:
                verify(a.run, a.contacts / folder.name, folder)
            except Exception as exc:
                (folder / "verification.json").write_text(
                    json.dumps(dict(status="verification_error", error=repr(exc)))
                )
                print(folder.name, "verification_error", repr(exc), flush=True)


if __name__ == "__main__":
    main()
