"""Choose contact patches on this replay's moving mesh in hinge-to-edge, front, up coordinates."""

from common import *
from scipy.spatial import cKDTree


def slices(tri, z):
    part = tri[(tri[:, :, 2].min(1) < z) & (tri[:, :, 2].max(1) > z)]
    ends = []
    for t in part:
        h = []
        for p, q in zip(t, np.roll(t, 1, axis=0)):
            if (p[2] - z) * (q[2] - z) < 0:
                h.append(p + (q - p) * (z - p[2]) / (q[2] - p[2]))
        if len(h) == 2:
            ends.append(h)
    return np.array(ends)


def cross(lines, x):
    a, b = lines[:, 0], lines[:, 1]
    idx = (a[:, 0] - x) * (b[:, 0] - x) < 0
    return np.sort(
        a[idx, 1] + (b[idx, 1] - a[idx, 1]) * (x - a[idx, 0]) / (b[idx, 0] - a[idx, 0])
    )


def feature(k):
    P = ROOT / "profiles" / k
    m = np.load(P / "model.npz")
    tri = m["tri"]
    size = tri.max((0, 1))
    s = read(P / "source.json")
    b, e = s["window"]
    opening = k.startswith("open")
    old = m["pads"][b:e]
    mid = np.median(old, axis=0)
    W, th, H = size
    kind = (
        "handle"
        if k in ("open_the_microwave_part1", "open_the_microwave_right_arm_part1")
        else "rim" if opening else "push"
    )
    slots = [0, 1, 2] if opening else [1, 2, 3]
    ref = mid[slots]
    x0 = np.clip(np.median(ref[:, 0]), 0.43 * W, 0.92 * W)
    # Use a visible, mechanically useful free-edge patch rather than the hinge.
    if kind == "handle":
        z0 = np.clip(np.median(ref[:, 2]), H * 0.32, H * 0.70)
        lines = slices(tri, z0)
        rod = lines[lines[:, :, 1].min(1) > th * 0.53]
        assert len(rod) > 0
        x0 = (rod[:, :, 0].min() + rod[:, :, 0].max()) * 0.5
        xs = np.array([x0, x0 - 0.001, x0 + 0.001])
        zs = z0 + np.array([0.006, 0.006, -0.008])
    elif kind == "rim":
        xs = x0 + np.clip(ref[:, 0] - np.median(ref[:, 0]), -0.025, 0.025)
        if abs(xs[1] - xs[2]) < 0.009:
            xs[2] = xs[1] + (0.013 if xs[1] + 0.013 < W - 0.01 else -0.013)
        zs = H - np.array([0.011, 0.008, 0.012])
    else:
        xs = x0 + np.clip(ref[:, 0] - np.median(ref[:, 0]), -0.024, 0.024)
        z0 = np.clip(np.median(ref[:, 2]), H * 0.25, H * 0.78)
        zs = z0 + np.clip(ref[:, 2] - np.median(ref[:, 2]), -0.021, 0.021)
    if k == "close_the_microwave_right_arm":
        zs = zs - np.mean(zs) + 0.22 * H
    goal = []
    for j, (x, z) in enumerate(zip(xs, zs)):
        values = cross(slices(tri, z), x)
        if kind == "handle":
            values = values[values > th * 0.50]
        assert len(values), (k, x, z)
        front = j == 0 or not opening
        goal.append(
            [x, float(values.max() + 0.0008 if front else values.min() - 0.0008), z]
        )
    write(
        P / "patch.json",
        dict(
            key=k,
            kind=kind,
            slots=slots,
            window=[b, e],
            side=s["side"],
            surface_targets=goal,
            mesh_size=size.tolist(),
            axis="hinge to free edge, outward, upwards",
        ),
    )


if __name__ == "__main__":
    for k in keys():
        feature(k)
