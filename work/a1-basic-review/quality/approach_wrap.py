"""Keep a load-bearing finger configuration in the object frame and acquire it from the palm side."""

from fit_affordance import *
from transfer_wrap import fit_wrist
from cup_search import ease
from scipy.spatial.transform import Rotation
from quality import FINGER_LOW, FINGER_HIGH


def run(phase, frame_offset, clearance, squeeze):
    key = "pour_Baijiu_left_arm"
    side = "L"
    obj = "liquors"
    base = HERE / key
    seed = dict(np.load(base / "worker.npz"))
    source = dict(
        np.load(base / "affordance" / f"pour_bottle-L-{phase}" / "worker.npz")
    )
    h = Human()
    arm = ArmSkin(h, side, seed["local"], seed["world_transform"], True)
    ref = ArmSkin(h, side, source["local"], source["world_transform"], True)
    fit = read(LAYOUT / key / "fit.json")
    b, e = next(interval(ev) for ev in events(fit, side) if ev["object"] == obj)
    T = object_data(key)[obj][3].cpu().numpy()
    i = b + frame_offset
    t = np.arange(len(T))

    def wrist(a):
        return a.vertices(coef=a.coeff[:, :1])[1][:, a.ids[a.js[3]]].cpu().numpy()

    original = wrist(arm)
    H = np.linalg.inv(T[i]) @ wrist(ref)[i]
    held = T @ H
    orig = arm.params().cpu().numpy()[:, 9:]
    closed = ref.params().cpu().numpy()[i, 9:].copy()
    # Positive flexion in the bounded Worker finger parameterization.
    for j in (6, 7, 9, 10, 12, 13, 15, 16):
        closed[j] += squeeze
    closed = np.clip(closed, FINGER_LOW, FINGER_HIGH)
    opened = closed.copy()
    for j in (6, 7, 9, 10, 12, 13, 15, 16):
        opened[j] *= 0.42
    opened[3:5] *= 0.65
    direction = H[:3, 3].copy()
    up = T[0, 2, :3]
    direction -= up * (direction @ up)
    direction /= np.linalg.norm(direction)
    seat = ease((t - b + 29) / 24)
    release = ease((t - e) / 23)
    reach = ease((t - b + 65) / 29) * (1 - release)
    close = ease((t - b + 13) / 13) * (1 - ease((t - e) / 10))
    away = (1 - seat) * clearance + 0.04 * ease((t - e) / 14)
    xyz = held[:, :3, 3] + (T[:, :3, :3] @ direction) * away[:, None]
    W = original.copy()
    W[:, :3, 3] += (xyz - original[:, :3, 3]) * reach[:, None]
    rel = Rotation.from_matrix(
        original[:, :3, :3].transpose(0, 2, 1) @ held[:, :3, :3]
    ).as_rotvec()
    W[:, :3, :3] = (
        original[:, :3, :3] @ Rotation.from_rotvec(rel * reach[:, None]).as_matrix()
    )
    fingers = (
        orig + (opened + (closed - opened) * close[:, None] - orig) * reach[:, None]
    )
    d = (
        base
        / "affordance"
        / f"pour_bottle-seated-{phase}-{frame_offset}-{clearance}-{squeeze}"
    )
    d.mkdir(parents=True, exist_ok=True)
    result = fit_wrist(arm, seed, W, fingers, reach)
    np.savez_compressed(d / "worker.npz", **result)
    z = dict(np.load(base / "affordance" / f"pour_bottle-L-{phase}" / "probe.npz"))
    export_probe(z, h, result, None, d / "probe.npz")
    write(
        d / "fit.json",
        {
            "family": "body_wrap",
            "native_template_frame": i,
            "palm_side_clearance_m": clearance,
            "extra_flexion_rad": squeeze,
        },
    )
    print(d, flush=True)


if __name__ == "__main__":
    for phase in (2, 1):
        for delta, clearance, flex in (
            (0, 0.06, 0.02),
            (18, 0.09, 0.10),
            (30, 0.06, 0.10),
        ):
            run(phase, delta, clearance, flex)
