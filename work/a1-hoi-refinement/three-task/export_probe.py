"""Export collision geometry and motion from the two rendered Worker skeletons."""

from common import *
from scipy.spatial import ConvexHull


def export(task):
    info, _, c, tri, M, aux = load(task)
    old, out = paths(task)
    side = c["side"][0].upper()
    z = dict(T=M, b=c["start"], e=c["end_exclusive"], **aux)
    p = RUN / "a1-worker-contact/cup"
    shapes = np.load(
        HERE / task / "hulls.npz" if task != "cup" else p / "oo3d_object1.hulls.npz"
    )
    for i, g in enumerate(shapes.values()):
        z["obj_" + str(i)] = g
    if task == "cup":
        z["rack_T"] = np.load(p / "oo3d_object2.mesh.npz")["T"][0]
        z["table"] = json.load(open(p / "source.json"))["table_top"]
        for i, g in enumerate(np.load(p / "oo3d_object2.hulls.npz").values()):
            z["rack_" + str(i)] = g
    for which, folder in [("before", old), ("after", out)]:
        d = np.load(folder / "worker.npz")
        h = Hand(Human(), side, d["local"], d["world_transform"], True)
        skin = load_skin(h.h, side, True)
        dom = skin["ids"][np.arange(len(skin["ids"])), skin["weight"].argmax(1)]
        P = np.concatenate(
            [
                h.vertices(h.local[i : i + 10]).cpu().numpy()
                for i in range(0, len(M), 10)
            ]
        )
        for j in [h.arm[-1], *h.digits]:
            name = h.h.short[j]
            v = P[:, dom == j]
            pos = v.mean(1)
            v = v - pos[:, None]
            base = v[(int(z["b"]) + int(z["e"])) // 2]
            u, _, vh = np.linalg.svd(base.T @ v)
            u[:, :, -1] *= np.linalg.det(u @ vh)[:, None]
            z[f"{which}_g_{name}"] = base[ConvexHull(base).vertices]
            z[f"{which}_pos_{name}"] = pos
            z[f"{which}_rot_{name}"] = (u @ vh).transpose(0, 2, 1)
    np.savez_compressed(out / "probe.npz", **z)


if __name__ == "__main__":
    for task in sys.argv[1:]:
        export(task)
