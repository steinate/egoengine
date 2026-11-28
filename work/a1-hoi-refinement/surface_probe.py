"""Export the selected contact window on a passive articulated link only."""

from surface_fit import *
from track import loadcache
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from pathlib import Path

sys.path.insert(0, str(HERE / "three-task"))
from shapes import hulls


def export(key, v, isolated=False, before_variant=None):
    out = HERE / (key + "-" + v)
    parts, table, _ = geometry(key)
    info = json.load(open(out / "retarget.json"))
    src, _ = inputs(key)
    for idx, c in enumerate(info["contacts"]):
        tri, M = parts[c["link"]]
        side = c["side"][0].upper()
        b = max(0, c["start"] - 20)
        e = c["end_exclusive"]
        ref = (b + e) // 2
        geom = loadcache(
            json.load(
                open(
                    src
                    / (
                        "tracking"
                        + ("-second" if c["link"] == "link1" else "")
                        + ".json"
                    )
                )
            )["cache"]
        )
        axis = geom["axis"] / np.linalg.norm(geom["axis"])
        A = M[b:e, :3, :3]
        q = np.unwrap(Rotation.from_matrix(A[0].T @ A).as_rotvec() @ axis)
        z = dict(
            T=M[b:e],
            q=q,
            axis=axis,
            origin=geom["origin"] * geom["scale"],
            b=c["start"] - b,
            e=e - b,
            frame0=b,
        )
        if "microwave" in key:
            hfile = out / "door-hulls.npz"
            if not hfile.exists():
                np.savez_compressed(
                    hfile, **{str(i): a for i, a in enumerate(hulls(key, tri))}
                )
            hull = list(np.load(hfile).values())
        else:
            points = tri.reshape(-1, 3)
            hull = [points[ConvexHull(points).vertices]]
        if "microwave" in key and not isolated:
            tri_body, body_mats = parts["housing"]
            hfile = out / "housing-hulls.npz"
            if not hfile.exists():
                np.savez_compressed(
                    hfile, **{str(i): a for i, a in enumerate(hulls(key, tri_body))}
                )
            z["housing_pose"] = body_mats[b]
            for j, V in enumerate(np.load(hfile).values()):
                z["housing_piece_" + str(j)] = V
        for j, V in enumerate(hull):
            z["obj_" + str(j)] = V
        before = HERE / (key + "-" + before_variant) if before_variant else old_dir(key)
        for which, folder in [("before", before), ("after", out)]:
            w = np.load(folder / "worker.npz")
            h = Hand(Human(), side, w["local"][b:e], w["world_transform"], True)
            from worker_skin import load_skin

            sk = load_skin(h.h, side, True)
            dom = sk["ids"][np.arange(len(sk["ids"])), sk["weight"].argmax(1)]
            P = np.concatenate(
                [
                    h.vertices(h.local[a : a + 12]).cpu().numpy()
                    for a in range(0, e - b, 12)
                ]
            )
            for j in [h.arm[-1], *h.digits]:
                name = h.h.short[j]
                v = P[:, dom == j]
                p = v.mean(1)
                v = v - p[:, None]
                base = v[ref - b]
                u, _, vh = np.linalg.svd(base.T @ v)
                u[:, :, -1] *= np.linalg.det(u @ vh)[:, None]
                z[f"{which}_g_{name}"] = base[ConvexHull(base).vertices]
                z[f"{which}_pos_{name}"] = p
                z[f"{which}_rot_{name}"] = (u @ vh).transpose(0, 2, 1)
        np.savez_compressed(out / f"window-{idx}.npz", **z)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    parser.add_argument("variant")
    parser.add_argument("--isolated", action="store_true")
    parser.add_argument("--before-variant")
    args = parser.parse_args()
    export(args.key, args.variant, args.isolated, args.before_variant)
