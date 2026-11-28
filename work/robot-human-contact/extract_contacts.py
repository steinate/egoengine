"""Morphology-independent contact reference from recorded robot geometry.

The task identifier only locates inputs/outputs. No task-name conditions, human
reference pose, manually annotated grasp frames, or per-episode offsets.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from pxr import Usd, UsdGeom
from geometry import field_data


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def segments(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return list(zip(edges[::2], edges[1::2]))


def vertices(stage, root, frame):
    prim = stage.GetPrimAtPath(root)
    if not prim:
        raise ValueError("Robot adapter missing link " + root)
    out = []
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(p)
            v = np.asarray(mesh.GetPointsAttr().Get(float(frame)), dtype=float)
            T = np.asarray(
                UsdGeom.Xformable(p).ComputeLocalToWorldTransform(float(frame))
            ).T
            out.append(v @ T[:3, :3].T + T[:3, 3])
    if not out:
        raise ValueError("No gripper surfaces: " + root)
    return np.concatenate(out)


def opposed_material_pair(field, center, axis, width_hint):
    """Intersect the demonstrated closing line with one local material component.

    Uses geometry and robot morphology only. The small inward search handles
    robot surface points that both lie on an edge/top face rather than opposing
    inner jaw pads; never selects the largest component or the object back side.
    """
    _, sdf = field_data(field)
    z = np.load(field)
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    eps = 0.0005
    normal = np.array(
        [
            (
                sdf((center + np.eye(3)[i] * eps)[None] * 1000)[0]
                - sdf((center - np.eye(3)[i] * eps)[None] * 1000)[0]
            )
            for i in range(3)
        ]
    )
    normal /= max(np.linalg.norm(normal), 1e-12)
    span = float(np.linalg.norm(z["hi"] - z["lo"]))
    line = np.linspace(-span, span, 1601)
    best = None
    for inset in [0.0, 0.001, 0.003, 0.006]:
        pivot = center - normal * inset
        points = pivot + line[:, None] * axis
        d = sdf(points * 1000) * 0.001
        for b, e in segments(d < 0):
            if b == 0 or e == len(line):
                continue
            l = line[b - 1] + (line[b] - line[b - 1]) * d[b - 1] / (d[b - 1] - d[b])
            r = line[e - 1] + (line[e] - line[e - 1]) * (-d[e - 1]) / (d[e] - d[e - 1])
            width = r - l
            if width < 0.001:
                continue
            score = abs((l + r) / 2) + inset + abs(width - width_hint) * 0.1
            if best is None or score < best[0]:
                best = (score, np.stack([pivot + l * axis, pivot + r * axis]))
    if best is None:
        raise ValueError("No opposing material surfaces near demonstrated region")
    return best[1]


def extract(job, policy, out):
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    if job["missing"]:
        (out / "contacts.json").write_text(
            json.dumps(
                dict(status="missing_inputs", missing=job["missing"], job=job), indent=2
            )
        )
        return
    z = np.load(job["trajectory"])
    n = len(z["frame_index"])
    stage = Usd.Stage.Open(job["robot_replay"])
    tracks = {}
    for side, arm in [("L", "fl"), ("R", "fr")]:
        prim = stage.GetPrimAtPath("/World/Robot/lift2/lift2/" + arm + "/link6")
        tracks[side] = np.stack(
            [
                np.asarray(
                    UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(float(f))
                ).T
                for f in range(n)
            ]
        )
    np.savez_compressed(out / "robot-reference.npz", **tracks)
    fields = []
    for path in job["fields"]:
        T, sdf = field_data(path)
        if len(T) != n:
            continue
        fields.append((path, T, sdf))
    events = []
    diagnostics = []
    for side, arm, word in [("L", "fl", "left"), ("R", "fr", "right")]:
        gap = z["states." + word + "_gripper.position"].ravel()
        closed = gap < float(np.max(gap)) - policy["closed_below_max_gap_m"]
        for begin, end in segments(closed):
            if end - begin < policy["minimum_segment_frames"]:
                continue
            observations = []
            for f in range(begin, end, policy["contact_sample_stride"]):
                roots = [
                    "/World/Robot/lift2/lift2/" + arm + "/link" + str(k) for k in (7, 8)
                ]
                finger = [vertices(stage, p, f) for p in roots]
                origins = [
                    np.asarray(
                        UsdGeom.Xformable(
                            stage.GetPrimAtPath(p)
                        ).ComputeLocalToWorldTransform(float(f))
                    ).T[:3, 3]
                    for p in roots
                ]
                closing_axis = origins[0] - origins[1]
                closing_axis /= max(np.linalg.norm(closing_axis), 1e-12)
                # Cached replay stages may animate the arm but leave both jaws shut.
                # Reconstruct the source measured opening, once per robot morphology.
                mesh_gap = float(
                    (finger[0] @ closing_axis).min() - (finger[1] @ closing_axis).max()
                )
                inner_mid = (
                    (finger[0] @ closing_axis).min() + (finger[1] @ closing_axis).max()
                ) / 2
                flange = np.asarray(
                    UsdGeom.Xformable(
                        stage.GetPrimAtPath(
                            "/World/Robot/lift2/lift2/" + arm + "/link6"
                        )
                    ).ComputeLocalToWorldTransform(float(f))
                ).T
                center_shift = (flange[:3, 3] @ closing_axis - inner_mid) * closing_axis
                correction = (float(gap[f]) - mesh_gap) / 2
                finger = [
                    finger[0] + center_shift + correction * closing_axis,
                    finger[1] + center_shift - correction * closing_axis,
                ]
                best = None
                for path, T, sdf in fields:
                    patches = []
                    gaps = []
                    for v in finger:
                        local = (v - T[f, :3, 3]) @ T[f, :3, :3]
                        d = np.abs(sdf(local * 1000)) * 0.001
                        take = np.argsort(d)[: policy["nearest_patch_vertices"]]
                        patches.append(np.median(local[take], axis=0))
                        gaps.append(float(np.median(d[take])))
                    score = max(gaps)
                    if best is None or score < best[0]:
                        best = (score, path, patches, gaps)
                if best and best[0] <= policy["contact_distance_m"]:
                    object_T = next(T for path, T, _ in fields if path == best[1])
                    jaw_axis = (-closing_axis) @ object_T[f, :3, :3]
                    jaw_axis /= max(np.linalg.norm(jaw_axis), 1e-12)
                    observations.append(
                        dict(
                            frame=f,
                            field=best[1],
                            points=np.asarray(best[2]).tolist(),
                            gaps=best[3],
                            jaw_axis=jaw_axis.tolist(),
                            replay_mesh_gap_m=mesh_gap,
                            recorded_gap_m=float(gap[f]),
                            approach_axis=(
                                flange[:3, 0] @ object_T[f, :3, :3]
                            ).tolist(),
                        )
                    )
            # Choose the most consistently contacted body within this closed interval.
            # A change of object without opening is explicitly rejected for now.
            if not observations:
                diagnostics.append(
                    dict(
                        side=side,
                        start=int(begin),
                        end=int(end),
                        reason="no_opposed_surface_contact",
                    )
                )
                continue
            labels = [o["field"] for o in observations]
            field = max(sorted(set(labels)), key=labels.count)
            dominant = [o for o in observations if o["field"] == field]
            if len(dominant) < 0.8 * len(observations):
                diagnostics.append(
                    dict(
                        side=side,
                        start=int(begin),
                        end=int(end),
                        reason="multiple_objects_in_closed_interval",
                    )
                )
                continue
            raw_anchors = np.median([o["points"] for o in dominant], axis=0)
            jaw_axis = np.median([o["jaw_axis"] for o in dominant], axis=0)
            anchors = opposed_material_pair(
                field, raw_anchors.mean(0), jaw_axis, float(np.median(gap[begin:end]))
            )
            axis = anchors[1] - anchors[0]
            width = float(np.linalg.norm(axis))
            if width < 0.001:
                diagnostics.append(
                    dict(
                        side=side,
                        start=int(begin),
                        end=int(end),
                        reason="collapsed_contact_pair",
                    )
                )
                continue
            event = dict(
                side=side,
                closed_start=int(begin),
                contact_start=int(dominant[0]["frame"]),
                end_exclusive=int(end),
                field=field,
                object=Path(field).parent.name,
                robot_nearest_anchors_object_local_m=raw_anchors.tolist(),
                anchors_object_local_m=anchors.tolist(),
                opposition_axis_object_local=(axis / width).tolist(),
                contact_width_m=width,
                approach_axis_object_local=np.median(
                    [o["approach_axis"] for o in dominant], axis=0
                ).tolist(),
                samples=dominant,
                confidence=float(
                    len(dominant)
                    / max(1, len(range(begin, end, policy["contact_sample_stride"])))
                ),
            )
            events.append(event)
    cache = UsdGeom.BBoxCache(
        0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=True
    )
    supports = []
    for prim in stage.Traverse():
        name = prim.GetName().lower()
        if name not in ("table", "conveyor", "desk", "counter"):
            continue
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        bounds = np.array([box.GetMin(), box.GetMax()], float)
        if np.isfinite(bounds).all():
            supports.append(dict(path=str(prim.GetPath()), bounds=bounds.tolist()))
    report = dict(
        status="contacts_extracted" if events else "no_supported_contacts",
        job=job,
        policy_sha256=sha(Path(__file__).with_name("policy.json")),
        extractor_sha256=sha(__file__),
        source_trajectory_sha256=sha(job["trajectory"]),
        source_robot_replay_sha256=sha(job["robot_replay"]),
        events=events,
        supports=supports,
        diagnostics=diagnostics,
        seconds=time.monotonic() - started,
        note="Contact geometry only. No human IK or physical success claimed.",
    )
    (out / "contacts.json").write_text(json.dumps(report, indent=2))
    print(
        job["id"],
        report["status"],
        [
            (e["side"], e["object"], round(e["contact_width_m"] * 1000, 1))
            for e in events
        ],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--select", nargs="*", help="Selection only; never changes solver policy"
    )
    a = p.parse_args()
    policy = json.loads(Path(__file__).with_name("policy.json").read_text())
    jobs = json.loads(a.catalog.read_text())["jobs"]
    unknown = set(a.select or []) - {j["id"] for j in jobs}
    if unknown:
        raise ValueError("Unknown selected task IDs: " + str(sorted(unknown)))
    for j in jobs:
        if a.select and j["id"] not in a.select:
            continue
        out = a.output / j["id"]
        if out.exists():
            raise FileExistsError(out)
        try:
            extract(j, policy, out)
        except Exception as exc:
            out.mkdir(parents=True, exist_ok=True)
            (out / "failure.json").write_text(
                json.dumps({"error": repr(exc)}, indent=2)
            )
            print(j["id"], "FAILED", repr(exc), flush=True)


if __name__ == "__main__":
    main()
