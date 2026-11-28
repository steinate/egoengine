"""Derive support proxies by raycasting source geometry, never task offsets."""

import argparse, hashlib, json
from pathlib import Path
import numpy as np
import open3d as o3d
from pxr import Usd
from surface_cache import triangles, mesh_scene
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def support_patches(tri, hit_indices):
    """Connected horizontal surfaces hit by source contact rays.

    A source support root can include an entire warehouse. Its aggregate AABB
    must not turn that warehouse into one solid table-height collision slab.
    """
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(normals, axis=1)
    horizontal = (length > 1e-12) & (abs(normals[:, 2]) >= 0.95 * length)
    selected = np.flatnonzero(horizontal)
    if not len(selected):
        raise ValueError("No horizontal support faces")
    vertices, inv = np.unique(
        np.round(tri[selected].reshape(-1, 3), 5), axis=0, return_inverse=True
    )
    ids = inv.reshape(-1, 3)
    edges = np.concatenate([ids[:, [0, 1]], ids[:, [1, 2]], ids[:, [2, 0]]])
    graph = coo_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
        shape=(len(vertices), len(vertices)),
    )
    _, labels = connected_components(graph, directed=False)
    face_labels = labels[ids[:, 0]]
    hit_components = np.unique(face_labels[np.isin(selected, hit_indices)])
    if not len(hit_components):
        raise ValueError("Contact rays did not hit a horizontal support component")
    return [tri[selected[face_labels == label]] for label in hit_components]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--contacts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    for path in sorted(a.contacts.glob("*/contacts.json")):
        record = json.loads(path.read_text())
        if not record.get("events"):
            continue
        out = a.output / path.parent.name
        out.mkdir()
        try:
            stage = Usd.Stage.Open(record["job"]["robot_replay"])
            origins = []
            for e in record["events"]:
                T = np.load(e["field"])["T"][e["contact_start"]]
                center = np.asarray(e["anchors_object_local_m"]).mean(0)
                origins.append(T[:3, :3] @ center + T[:3, 3] + [0, 0, 0.02])
            origins = np.array(origins)
            supports = []
            for i, support in enumerate(record["supports"]):
                tri = triangles(stage.GetPrimAtPath(support["path"]))
                tree = mesh_scene(tri)
                rays = np.c_[origins, np.tile([0, 0, -1], (len(origins), 1))].astype(
                    "f"
                )
                cast = tree.cast_rays(o3d.core.Tensor(rays))
                hit = cast["t_hit"].numpy()
                valid = np.isfinite(hit) & (hit >= 0) & (hit < 1.5)
                if not valid.any():
                    continue
                # One horizontal proxy at a measured support height; full mesh
                # remains the independent hand collision check, including rails.
                heights = origins[valid, 2] - hit[valid]
                mesh = out / f"support-{i}.npz"
                np.savez_compressed(mesh, tri=tri.astype("f"))
                for component, patch in enumerate(
                    support_patches(tri, cast["primitive_ids"].numpy()[valid])
                ):
                    lo, hi = patch.min((0, 1)), patch.max((0, 1))
                    lo[2] = hi[2] - 0.04
                    supports.append(
                        dict(
                            path=support["path"],
                            bounds=[lo.tolist(), hi.tolist()],
                            mesh=str(mesh),
                            mesh_sha256=sha(mesh),
                            ray_hits_z=heights.tolist(),
                            support_component=component,
                            proxy_source="ray-hit connected horizontal source triangles",
                        )
                    )
            if not supports:
                raise ValueError("No support ray hits; do not guess a plane")
            result = dict(
                source_replay_sha256=sha(record["job"]["robot_replay"]),
                source_contacts_sha256=sha(path),
                supports=supports,
            )
            (out / "supports.json").write_text(json.dumps(result, indent=2))
            print(
                path.parent.name,
                "support heights",
                [s["bounds"][1][2] for s in supports],
                flush=True,
            )
        except Exception as exc:
            (out / "failure.json").write_text(json.dumps(dict(error=repr(exc))))
            print(path.parent.name, "FAILED", repr(exc), flush=True)


if __name__ == "__main__":
    main()
