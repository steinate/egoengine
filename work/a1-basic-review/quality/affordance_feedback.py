"""Hand-only transport correction for a grasp already demonstrated to carry the object."""

from pathlib import Path
import sys, json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from dynamic_passive import simulate


def clip(v, limit):
    return v / np.maximum(1.0, np.linalg.norm(v, axis=1, keepdims=True) / limit)


def tune(path, gain, delay):
    z = dict(np.load(path))
    T = z["T"]
    b, e = int(z["b"]), int(z["e"])
    n = len(T)
    t = np.arange(n)
    p = T[:, :3, 3]
    before = simulate(z, record=True)
    if before["contact_fraction"] < 0.95:
        raise ValueError("Acquire a stable transport grasp first")

    def smooth(v):
        v = np.clip(v, 0, 1)
        return v * v * (3 - 2 * v)

    phase = smooth((t - b - delay) / 22) * smooth((e + 22 - t) / 22)
    pos = np.zeros((n, 3))
    ang = np.zeros((n, 3))
    history = []
    best = np.inf
    for it in range(7):
        rot = Rotation.from_rotvec(ang).as_matrix()
        shift = p + pos - (rot @ p[:, :, None])[:, :, 0]
        trial = dict(z)
        for k, v in z.items():
            if k.startswith("after_pos_"):
                trial[k] = (rot @ v[:, :, None])[:, :, 0] + shift
            if k.startswith("after_rot_"):
                trial[k] = rot @ v
        r = simulate(trial, record=True)
        xyz = r.pop("xyz")
        ori = r.pop("rot")
        onrack = (
            any(x.startswith("rack_") for x in r["end_support_names"])
            and not r["end_hand_contact"]
        )
        score = (
            max(
                r["max_carry_error_mm"] / 25,
                r["max_carry_rotation_deg"] / 20,
                r["end_position_error_mm"] / 25,
                r["end_rotation_error_deg"] / 20,
            )
            + 2 * (not onrack)
            + 5 * (1 - r["contact_fraction"])
        )
        history.append({"score": score, **r})
        if score < best:
            best = score
            bestpos = pos.copy()
            bestang = ang.copy()
            root = path.parent / f"feedback-{gain}-{delay}"
            root.mkdir(exist_ok=True)
            np.savez_compressed(root / "transform.npz", rotation=rot, translation=shift)
        else:
            pos = bestpos.copy()
            ang = bestang.copy()
        if score < 1 and onrack:
            break
        err = p - xyz
        rr = Rotation.from_matrix(T[:, :3, :3] @ ori.transpose(0, 2, 1)).as_rotvec()
        # Fade out after support transfer. Never correct acquisition from a failed transport result.
        pos = clip(
            pos + gain * phase[:, None] * gaussian_filter1d(err, 5, axis=0), 0.055
        )
        ang = clip(ang + gain * phase[:, None] * gaussian_filter1d(rr, 5, axis=0), 0.70)
    (root / "search.json").write_text(json.dumps(history, indent=1))
    print(root.name, best, flush=True)


if __name__ == "__main__":
    tune(Path(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]))
