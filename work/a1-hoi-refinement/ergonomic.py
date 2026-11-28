"""Choose a smooth elbow swivel and share pronation while fixing the grasp pose in world space."""

from solve_hoi import *
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from validate import validate
from interaction import inspect
import sys


def smooth_rotation(m, sigma):
    # Average rotation matrices and project back to SO(3), independent of Euler-angle wrap.
    avg = gaussian_filter1d(m, sigma, axis=0, mode="nearest")
    u, _, v = np.linalg.svd(avg)
    u[:, :, -1] *= np.linalg.det(u @ v)[:, None]
    return u @ v


def ergo(key, version):
    src = HERE / (key + "-" + version)
    out = HERE / (key + "-ergo")
    out.mkdir(exist_ok=True)
    data = dict(np.load(src / "worker.npz"))
    loc = data["local"]
    h = Human()
    h.world = data["world_transform"]
    info = json.load(open(src / "retarget.json"))
    results = []
    for side in set(x["side"][0].upper() for x in info["contacts"]):
        g = np.stack([h.fk(v) for v in loc])
        sh, el, ha = [h.idx(side + "_" + x) for x in ("Upperarm", "Forearm", "Hand")]
        sw = unit(g[:, ha, :3, 3] - g[:, sh, :3, 3])
        axis = unit(g[:, ha, :3, 3] - g[:, el, :3, 3])
        hand = g[:, ha, :3, :3]
        upper = g[:, sh, :3, :3]
        fore = g[:, el, :3, :3]
        parent = g[:, h.parents[sh], :3, :3]
        delta = h.rest[ha, :3, :3].T
        choices = []
        cost = []
        for swing in np.linspace(-0.95, 0.95, 21):
            S = Rotation.from_rotvec(sw * swing).as_matrix()
            elbow = g[:, sh, :3, 3] + (
                S @ (g[:, el, :3, 3] - g[:, sh, :3, 3])[..., None]
            ).squeeze(-1)
            outward = (
                (elbow - g[:, sh, :3, 3])
                @ (-h.world[:3, 0])
                * (1 if side == "R" else -1)
            )
            for twist in np.linspace(-0.78, 0.78, 17):
                roll = Rotation.from_rotvec(axis * twist).as_matrix()
                parent_hand = S @ roll @ fore
                wr = delta @ parent_hand.transpose(0, 2, 1) @ hand
                a = Rotation.from_matrix(wr).as_euler("YXZ")
                excess = np.maximum(0.0, abs(a) - [1.0, 0.55, 0.58])
                cost.append(
                    (excess**2).sum(1) * 10
                    + 0.12 * (a * a).sum(1)
                    + 0.5 * swing**2
                    + 0.36 * twist**2
                    + 15 * np.maximum(0.02 - outward, 0.0)
                )
                choices.append((swing, twist))
        choices = np.asarray(choices)
        cost = np.stack(cost, axis=1)
        from scipy.spatial.distance import cdist

        trans = 15 * cdist(choices, choices, "sqeuclidean")
        v = cost[0]
        back = []
        for c in cost[1:]:
            al = v[:, None] + trans
            b = al.argmin(0)
            v = al[b, np.arange(len(b))] + c
            back.append(b)
        ix = [v.argmin()]
        for b in back[::-1]:
            ix.append(b[ix[-1]])
        q = gaussian_filter1d(choices[ix[::-1]], 2, axis=0, mode="nearest")
        S = Rotation.from_rotvec(sw * q[:, :1]).as_matrix()
        F = Rotation.from_rotvec(axis * q[:, 1:]).as_matrix()
        ur = S @ upper
        er = S @ F @ fore
        for j, p, r in [(sh, parent, ur), (el, ur, er), (ha, er, hand)]:
            loc[:, j, :3, :3] = p.transpose(0, 2, 1) @ r
        dofs = [sh, el, ha] + [
            h.idx(side + "_" + n + str(i)) for n in h.fingers for i in (1, 2, 3)
        ]
        # Blend sudden jumps locally. The collision and contact audits are rerun on the resulting skin.
        for j in dofs:
            m = loc[:, j, :3, :3]
            rot = Rotation.from_matrix(m)
            angle = (rot[1:] * rot[:-1].inv()).magnitude()
            alpha = np.clip(
                gaussian_filter1d(np.r_[0, angle], 1) / 0.15 - 0.35, 0.0, 1.0
            )[:, None]
            sm = smooth_rotation(m, 2.8)
            loc[:, j, :3, :3] = (
                rot
                * Rotation.from_rotvec(
                    (rot.inv() * Rotation.from_matrix(sm)).as_rotvec() * alpha
                )
            ).as_matrix()
        rr = Rotation.from_matrix(h.rest[ha, :3, :3].T @ loc[:, ha, :3, :3])
        results.append(
            dict(
                side=side,
                max_wrist_step_deg=float(
                    np.rad2deg((rr[1:] * rr[:-1].inv()).magnitude()).max()
                ),
                wrist_p95_abs_euler_deg=np.quantile(
                    abs(rr.as_euler("YXZ", degrees=True)), 0.95, axis=0
                ).tolist(),
            )
        )
    np.savez_compressed(out / "worker.npz", **data)
    (out / "retarget.json").write_text(json.dumps(info, indent=2))
    (out / "ergonomics.json").write_text(json.dumps(results, indent=2))
    validate(key, out.name)
    inspect(key, out.name)


if __name__ == "__main__":
    ergo(*sys.argv[1:])
