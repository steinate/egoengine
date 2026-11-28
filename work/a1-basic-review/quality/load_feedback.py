"""Iterative hand-only corrections from a passive rollout, with bounded corrections to protect registration."""

from dynamic_passive import *
from scipy.ndimage import gaussian_filter1d
from search_offsets import ease


def feedback(z, rounds):
    T = z["T"]
    b, e = int(z["b"]), int(z["e"])
    n = len(T)
    phase = ease((np.arange(n) - b + 16) / 18) * ease((e + 25 - np.arange(n)) / 31)
    tr = np.zeros((n, 3))
    rv = np.zeros((n, 3))
    history = []
    best = None
    for it in range(rounds):
        R = Rotation.from_rotvec(rv).as_matrix()
        p = T[:, :3, 3] + tr - (R @ T[:, :3, 3, None])[..., 0]
        trial = dict(z)
        for k, v in z.items():
            if k.startswith("after_pos_"):
                trial[k] = (R @ v[..., None])[..., 0] + p
            if k.startswith("after_rot_"):
                trial[k] = R @ v
        out = simulate(trial, record=True)
        xyz = out.pop("xyz")
        rot = out.pop("rot")
        cost = (
            max(out["max_carry_error_mm"] / 25, out["max_carry_rotation_deg"] / 20)
            + (1 - out["contact_fraction"]) * 5
        )
        history.append(out)
        if best is None or cost < best[0]:
            best = (cost, dict(tr=tr.copy(), rv=rv.copy(), R=R.copy(), p=p.copy()), out)
        if out["passed"]:
            break
        terr = T[:, :3, 3] - xyz
        ang = Rotation.from_matrix(T[:, :3, :3] @ rot.transpose(0, 2, 1)).as_rotvec()
        if cost > 2 * best[0]:
            tr = best[1]["tr"].copy()
            rv = best[1]["rv"].copy()
        tr = clamp(
            tr + gaussian_filter1d(terr * phase[:, None], 5, axis=0) * 0.28, 0.013
        )
        rv = clamp(rv + gaussian_filter1d(ang * phase[:, None], 5, axis=0) * 0.28, 0.22)
    return best, history


if __name__ == "__main__":
    p = Path(sys.argv[1])
    z = dict(np.load(p / "probe.npz"))
    best, curve = feedback(z, 14)
    print(best[2])
    np.savez_compressed(p / "correction.npz", **best[1])
    (p / "feedback.json").write_text(json.dumps(curve))
