"""Use the exact existing cup test rig and replace the hand with the current candidate skin."""

from quality import *
from scipy.spatial import ConvexHull
from solve_hoi import Hand
from worker_skin import load_skin


def export():
    key = "hang_the_cup_on_rack_left_arm"
    d = np.load(HERE / key / "worker.npz")
    char = Human()
    side = "L"
    z = dict(np.load(RUN / "a1-hoi-refinement/three-task/cup-feedback/probe.npz"))
    z["table_corners"] = np.array(read(LAYOUT / key / "fit.json")["table_corners"])
    h = Hand(char, side, d["local"], d["world_transform"], True)
    s = load_skin(char, side, True)
    dom = s["ids"][np.arange(len(s["ids"])), s["weight"].argmax(1)]
    P = np.concatenate(
        [
            h.vertices(h.local[i : i + 12]).cpu().numpy()
            for i in range(0, len(h.local), 12)
        ]
    )
    for j in [h.arm[-1], *h.digits]:
        name = char.short[j]
        v = P[:, dom == j].astype(float)
        pos = v.mean(1)
        v -= pos[:, None]
        base = v[(int(z["b"]) + int(z["e"])) // 2]
        u, _, vh = np.linalg.svd(base.T @ v)
        u[:, :, -1] *= np.linalg.det(u @ vh)[:, None]
        z["after_g_" + name] = base[ConvexHull(base).vertices]
        z["after_pos_" + name] = pos
        z["after_rot_" + name] = (u @ vh).transpose(0, 2, 1)
    dr = HERE / key / "physics"
    dr.mkdir(exist_ok=True)
    np.savez_compressed(dr / "probe.npz", **z)


if __name__ == "__main__":
    export()
