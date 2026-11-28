from pathlib import Path
import sys
import numpy as np
HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]
from scipy.spatial import ConvexHull
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def hulls(task, tri):
    """Split connected mesh islands, then CoACD each large concave island independently."""
    sys.path.insert(0, str(RUN / "a1-worker-contact/lib"))
    import coacd, fast_simplification

    verts, indices = np.unique(
        np.round(tri.reshape(-1, 3), 6), axis=0, return_inverse=True
    )
    ff = indices.reshape(-1, 3)
    a, b = ff[:, [0, 1, 2]].flatten(), ff[:, [1, 2, 0]].flatten()
    _, groups = connected_components(
        coo_matrix((np.ones_like(a), (a, b)), shape=(len(verts),) * 2), directed=False
    )
    pieces = []
    for i in np.unique(groups):
        f = ff[groups[ff[:, 0]] == i]
        idx, inv = np.unique(f, return_inverse=True)
        v = verts[idx]
        f = inv.reshape(-1, 3)
        if len(v) < 4 or np.min(np.ptp(v, axis=0)) < 0.0002:
            continue
        try:
            h = ConvexHull(v)
        except Exception:
            continue
        volume = abs(
            np.sum(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])))
            / 6
        )
        if volume > 0.90 * h.volume or len(v) < 18:
            pieces.append(v[h.vertices])
            continue
        if len(f) > 4000:
            v, f = fast_simplification.simplify(v, f, target_count=4000)
        coacd.set_log_level("off")
        chunks = coacd.run_coacd(
            coacd.Mesh(v, f.astype(np.int32)),
            threshold=0.028,
            preprocess_resolution=70,
            resolution=1400,
            mcts_nodes=6,
            mcts_iterations=30,
            max_convex_hull=30,
            seed=19,
        )
        pieces.extend(a for a, b in chunks if len(a) > 3)
    assert pieces
    return pieces


if __name__ == "__main__":
    from common import load
    for task in ["knob", "drawer"]:
        _, _, _, tri, _, _ = load(task)
        p = HERE / task / "hulls.npz"
        if not p.exists():
            np.savez_compressed(
                p, **{"h" + str(i): v for i, v in enumerate(hulls(task, tri))}
            )
        print(task, len(np.load(p).files), flush=True)
