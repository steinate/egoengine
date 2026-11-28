"""Check whether opposing contact sites have enough room at the calibrated image boundary."""

from common import *


def check(k, tag):
    dest = ROOT / "audit" / k
    profile = ROOT / "profiles" / k
    T = np.load(profile / "model.npz")["T"]
    rec = (
        read(profile / "patch.json")
        if tag == "before"
        else read(ROOT / "final" / k / "recipe.json")["patch"]
    )
    begin, end = rec["window"]
    sites = np.array(rec["surface_targets"])
    for view in config(k)["views"]:
        f = dest / (tag + "-" + view + "-view.json")
        audit = read(f)
        a = np.load(REG / k / "views" / view / "extrinsics.npz")
        K = a["K_fx_fy_cx_cy"]
        C = a["T_camera_cv_from_world"] @ T
        xyz = sites @ C[:, :3, :3].transpose(0, 2, 1) + C[:, None, :3, 3]
        uv = xyz[:, :, :2] / xyz[:, :, 2:] * K[:, None, :2] + K[:, None, 2:]
        margin = np.concatenate([uv, [640, 360] - uv], axis=2).min(2)
        inside = (margin >= 12) & (xyz[:, :, 2] > 0)
        ok = (
            inside.sum(1) >= 2
            if rec["kind"] == "push"
            else inside[:, 0] & inside[:, 1:].any(1)
        )
        audit.update(
            opposing_sites_framed_fraction=float(ok[begin:end].mean()),
            framing_margin_px=12,
        )
        write(f, audit)


if __name__ == "__main__":
    for k in keys():
        check(k, "before")
        if (ROOT / "final" / k / "recipe.json").exists():
            check(k, "after")
