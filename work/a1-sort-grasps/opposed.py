"""Verify opposing surface normals on actual distal skin samples during each support frame."""

from extract_mesh import *
from grip import Surface
from scipy.ndimage import map_coordinates
import sys


def test(k):
    dr = ROOT / "final" / k
    h = Rig(RUN)
    r = read(dr / "recipe.json")
    d = np.load(dr / "worker.npz")
    g = h.fk(d["local"], d["world_transform"])
    result = {}
    for e in r["events"]:
        name = e["object"]
        m = np.load(ROOT / "profiles" / k / (name + ".npz"))
        surface = Surface(m["tri"])
        gradient = np.gradient(surface.field, surface.step)
        side = e["side"]
        skin = np.load(RUN / "a1-joint-replan" / ("skin-" + side + ".npz"))
        groups = [
            np.flatnonzero(skin["dom"] == h.idx(side + "_" + f + "3"))
            for f in ["Thumb", "Index", "Mid", "Ring", "Pinky"]
        ]
        inv = np.linalg.inv(m["T"])
        flags = []
        for b in range(e["start"], e["end_exclusive"], 16):
            end = min(b + 16, e["end_exclusive"])
            allp = skin_points(RUN, side, g[b:end], slice(None))
            allp = (
                allp @ inv[b:end, :3, :3].transpose(0, 2, 1) + inv[b:end, None, :3, 3]
            )
            for pp in allp:
                patches = []
                for ix, group in enumerate(groups):
                    pts = pp[group]
                    sd = surface.sdf(pts)
                    mask = (abs(sd) <= 0.0045) & (
                        np.linalg.norm(
                            pts - np.array(e["targets_object_m"])[ix], axis=1
                        )
                        < 0.019
                    )
                    ids = np.where(mask)[0]
                    ids = ids[np.argsort(abs(sd[ids]))[:20]]
                    pts = pts[ids]
                    xi = ((pts - surface.origin) / surface.step).T
                    normal = np.array(
                        [
                            map_coordinates(
                                v, xi, order=1, mode="nearest", prefilter=False
                            )
                            for v in gradient
                        ]
                    ).T
                    normal /= np.maximum(
                        np.linalg.norm(normal, axis=1, keepdims=True), 1e-5
                    )
                    patches.append((pts, normal))
                p, n = patches[0]
                count = 0
                for other, o in patches[1:]:
                    if not len(other) or not len(p):
                        continue
                    ray = p[:, None] - other
                    span = np.linalg.norm(ray, axis=-1)
                    ray /= np.maximum(span[:, :, None], 1e-5)
                    count += int(
                        np.any(
                            (span > 0.009)
                            & ((n @ o.T) < -0.30)
                            & ((ray * n[:, None]).sum(-1) > 0.16)
                            & ((ray * o).sum(-1) < -0.16)
                        )
                    )
                flags.append(count)
        result[name] = dict(
            fraction=float(np.mean(np.array(flags) >= 1)),
            thumb_opposes_two_fraction=float(np.mean(np.array(flags) >= 2)),
            held_frames=len(flags),
        )
        np.savez_compressed(
            dr / (name + "-normal-opposition.npz"), count=np.array(flags)
        )
    write(dr / "opposition.json", result)
    print(k, result, flush=True)


if __name__ == "__main__":
    test(sys.argv[1])
