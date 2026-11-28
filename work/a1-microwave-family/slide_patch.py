"""Move a grip along a continuous rim or bar to keep its opposing finger pads in frame."""

from common import *
from features import cross, slices
from clearance_path import translate


def slide(k, src, tag, dx, dz):
    seed = ROOT / "trials" / src / k
    rec = read(seed / "recipe.json")
    p = rec["patch"]
    model = np.load(ROOT / "profiles" / k / "model.npz")
    T = model["T"]
    tri = model["tri"]
    data = dict(np.load(seed / "worker.npz"))
    h = Rig(RUN)
    l = data["local"]
    g = h.fk(l, data["world_transform"])
    a = np.array(p["surface_targets"])
    new = a.copy()
    new += np.array([float(dx), 0, float(dz)])
    for j, (x, y, z) in enumerate(new):
        v = cross(slices(tri, z), x)
        if p["kind"] == "handle":
            v = v[v > p["mesh_size"][1] * 0.53]
        if not len(v):
            raise ValueError("No opposing faces on this slice")
        old = cross(slices(tri, a[j, 2]), a[j, 0])
        old = old[old > p["mesh_size"][1] * 0.53] if p["kind"] == "handle" else old
        take = max if j == 0 else min
        new[j, 1] = take(v) + a[j, 1] - take(old)
    t = np.arange(len(l))
    b, e = p["window"]
    weight = np.minimum(
        np.clip((t - b + 38) / 32, 0, 1), np.clip((e + 38 - t) / 32, 0, 1)
    )
    weight = weight**2 * (3 - 2 * weight)
    translate(h, l, g, p["side"], T, np.mean(new - a, axis=0) * weight[:, None])
    p["surface_targets"] = new.tolist()
    dest = ROOT / "trials" / tag / k
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "worker.npz", **data)
    rec.update(
        variant=tag,
        parent_trial=src,
        parent_sha256=digest(seed / "worker.npz"),
        surface_slide=[float(dx), float(dz)],
    )
    write(dest / "recipe.json", rec)


if __name__ == "__main__":
    slide(*sys.argv[1:])
