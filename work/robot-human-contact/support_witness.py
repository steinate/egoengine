"""Exact support-mesh intersections become local hand-vertex halfspaces.

These constraints augment, rather than replace, object SDFs and support boxes.
Every candidate is rechecked against complete source meshes. No task labels,
hand-edited frames, signed-volume assumption for open meshes, or source edits.
"""

import numpy as np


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
                        failed_frames.add((body, f))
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
                        for vertex in np.unique(vertex_ids[segment]):
                            key = (body, f, int(vertex), mesh_id, int(face))
                            self.planes[key] = (normal.copy(), float(normal @ center))
        return dict(
            passed=not failed_frames,
            intersections=intersections,
            failed_hand_frames=len(failed_frames),
            retained_planes=len(self.planes),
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
