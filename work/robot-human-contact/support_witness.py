"""Exact support-mesh intersections become local hand-vertex halfspaces.

These constraints augment, rather than replace, object SDFs and support boxes.
Every candidate is rechecked against complete source meshes. No task labels,
hand-edited frames, signed-volume assumption for open meshes, or source edits.
"""

import numpy as np

from visual_policy import PROFILE

CONTACT_TOLERANCE_M = PROFILE["penetration_review_mm"] / 1000


def crossing_depth(starts, ends, hit, normals, reference):
    """Depth beyond an oriented local surface; not an open-mesh volume SDF.

    Reference is the hand bulk for edges and the preceding point for sweeps.
    A sweep exiting a shallow contact may be conservatively counted as depth.
    """
    point = starts + hit[:, None] * (ends - starts)
    normal = normals.copy()
    normal[np.sum((reference - point) * normal, axis=1) < 0] *= -1
    da = np.sum((starts - point) * normal, axis=1)
    db = np.sum((ends - point) * normal, axis=1)
    return np.maximum(0.0, -np.minimum(da, db))


class SupportWitnesses:
    def __init__(self, paths, triangles):
        import open3d as o3d
        from surface_cache import mesh_scene

        self.o3d = o3d
        self.meshes = []
        for path in sorted(set(map(str, paths))):
            tri = np.load(path)["tri"]
            self.meshes.append((tri, mesh_scene(tri)))
        self.edges = {
            body: np.unique(
                np.sort(
                    np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]),
                    axis=1,
                ),
                axis=0,
            )
            for body, tri in triangles.items()
        }
        self.planes = {}

    def review(self, positions, start):
        intersections = 0
        maximum_depth = 0.0
        raw_frames = set()
        failed_frames = set()
        for body, sequence in positions.items():
            if body not in self.edges:
                continue
            edges = self.edges[body]
            for t, xyz in enumerate(sequence):
                f = start + t
                starts, ends = xyz[edges[:, 0]], xyz[edges[:, 1]]
                vertex_ids = edges.copy()
                swept = np.zeros(len(edges), bool)
                if t:
                    starts = np.concatenate([starts, sequence[t - 1]])
                    ends = np.concatenate([ends, xyz])
                    ids = np.arange(len(xyz))
                    vertex_ids = np.concatenate([vertex_ids, np.c_[ids, ids]])
                    swept = np.r_[swept, np.ones(len(xyz), bool)]
                delta = ends - starts
                length = np.linalg.norm(delta, axis=1)
                valid = np.flatnonzero(length > 0.0002)
                for mesh_id, (tri, tree) in enumerate(self.meshes):
                    rays = np.c_[starts[valid], delta[valid]].astype("f")
                    cast = tree.cast_rays(self.o3d.core.Tensor(rays), nthreads=1)
                    hit = cast["t_hit"].numpy()
                    ids = valid[
                        (hit * length[valid] > 0.0001)
                        & ((1 - hit) * length[valid] > 0.0001)
                    ]
                    faces = cast["primitive_ids"].numpy()[
                        (hit * length[valid] > 0.0001)
                        & ((1 - hit) * length[valid] > 0.0001)
                    ]
                    intersections += len(ids)
                    if len(ids):
                        raw_frames.add((body, f))
                    for segment, face in zip(ids, faces):
                        triangle = tri[int(face)]
                        normal = np.cross(
                            triangle[1] - triangle[0], triangle[2] - triangle[0]
                        )
                        norm = np.linalg.norm(normal)
                        if norm < 1e-12:
                            continue
                        normal = normal / norm
                        center = triangle.mean(0)
                        # For swept points preserve the previously clear side.
                        # For a penetrating hand edge keep its vertices on the
                        # side containing the bulk of the hand, not inside a rail.
                        reference = (
                            starts[segment]
                            if swept[segment]
                            else np.median(xyz, axis=0)
                        )
                        if np.dot(reference - center, normal) < 0:
                            normal = -normal
                        depth = max(
                            0.0,
                            -float(
                                min(
                                    (starts[segment] - center) @ normal,
                                    (ends[segment] - center) @ normal,
                                )
                            ),
                        )
                        maximum_depth = max(maximum_depth, depth)
                        if depth <= CONTACT_TOLERANCE_M:
                            continue
                        failed_frames.add((body, f))
                        signed = (xyz - center) @ normal
                        projected = xyz - signed[:, None] * normal
                        nearby = np.all(
                            (projected >= triangle.min(0) - 0.01)
                            & (projected <= triangle.max(0) + 0.01),
                            axis=1,
                        )
                        # Constrain all vertices on the forbidden side of this
                        # finite local patch, not only the two first edge hits.
                        # Otherwise adjacent edges can replace each other over
                        # successive retries without clearing the rail.
                        affected = np.union1d(
                            vertex_ids[segment],
                            np.flatnonzero(nearby & (signed < 0.0005)),
                        )
                        for vertex in affected:
                            key = (body, f, int(vertex), mesh_id, int(face))
                            self.planes[key] = (normal.copy(), float(normal @ center))
        return dict(
            passed=not failed_frames,
            intersections=intersections,
            failed_hand_frames=len(failed_frames),
            retained_planes=len(self.planes),
            intersection_hand_frames=len(raw_frames),
            strict_zero_intersections=intersections == 0,
            max_local_plane_crossing_depth_mm=maximum_depth * 1000,
            contact_tolerance_mm=CONTACT_TOLERANCE_M * 1000,
        )

    def frame_planes(self, body, frame):
        # Deduplicate coplanar triangles of the same rail/surface.
        unique = {}
        for (b, f, vertex, mesh, face), (normal, offset) in self.planes.items():
            if b == body and f == frame:
                key = (vertex, *np.round(normal, 6), round(offset, 6))
                unique[key] = (vertex, normal, offset)
        return list(unique.values())


def selftest():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "plane.npz"
        np.savez(
            path,
            tri=np.array(
                [
                    [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.0]],
                    [[-2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, 2.0, 0.0]],
                ]
            ),
        )
        tri = np.array([[0, 1, 2]])
        witness = SupportWitnesses([path], {"hand": tri})
        crossed = np.array([[[-0.1, 0.0, -0.01], [0.1, 0.0, 0.02], [0.0, 0.1, 0.02]]])
        assert not witness.review({"hand": crossed}, 8)["passed"]
        planes = witness.frame_planes("hand", 8)
        assert planes and any(vertex == 0 for vertex, _, _ in planes)
        assert all(normal[2] > 0.99 for _, normal, _ in planes)
        minor = crossed.copy()
        minor[..., 2] = np.maximum(minor[..., 2], -0.001)
        minor_check = witness.review({"hand": minor}, 8)
        assert minor_check["passed"] and not minor_check["strict_zero_intersections"]
        assert minor_check["max_local_plane_crossing_depth_mm"] <= 1.001
        safe = crossed.copy()
        safe[..., 2] = 0.01
        assert witness.review({"hand": safe}, 8)["passed"]
        swept = np.repeat(safe, 2, 0)
        swept[1, :, 2] = -0.01
        assert not witness.review({"hand": swept}, 10)["passed"]
        assert witness.frame_planes("hand", 11)
    print(
        "Open support mesh: edge/swept collisions caught, outward halfspaces, clear pose PASS"
    )


if __name__ == "__main__":
    selftest()
