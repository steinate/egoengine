"""Measure attached-frame motion of each active distal pad; report knob sweep in world reference axes."""

from solve_hoi import *
from track import loadcache
from mechanism import root_series
import sys


def measure(key, version):
    out = HERE / (key + "-" + version)
    src, _ = inputs(key)
    w = dict(np.load(out / "worker.npz"))
    parts, _, raw = geometry(key)
    h = Human()
    info = json.load(open(out / "retarget.json"))
    allstats = []
    for row in info["contacts"]:
        b, e, part = row["start"], row["end_exclusive"], row["link"]
        s = row["side"][0].upper()
        f = Hand(h, s, w["local"][b:e], w["world_transform"])
        p = f.vertices(f.local)[:, f.tips[row["digits"]]].cpu().numpy()
        m = parts[part][1][b:e]
        canonical = (p - m[:, :3, 3][:, None]) @ m[:, :3, :3]
        shift = canonical - np.median(canonical, axis=0)
        r = dict(
            side=s,
            start=b,
            end_exclusive=e,
            pad_anchor_drift_p95_mm=round(
                float(np.quantile(np.linalg.norm(shift, axis=-1), 0.95) * 1000), 2
            ),
        )
        if row["mode"] == "turn":
            model = loadcache(json.load(open(src / "tracking.json"))["cache"])
            axis = unit(model["axis"])
            root = root_series(raw, key)[b:e]
            xyz = (p - root[:, :3, 3][:, None]) @ root[:, :3, :3] - model[
                "origin"
            ] * model["scale"]
            a = xyz[0, 0]
            u = unit(a - axis * (a @ axis))
            v = np.cross(axis, u)
            theta = np.unwrap(np.arctan2(xyz @ v, xyz @ u), axis=0)
            q = np.load(src / "q-tracked.npy")[b:e]
            r.update(
                object_deg=round(float(np.rad2deg(q[-1] - q[0])), 1),
                digit_deg=np.round(
                    np.rad2deg(np.median(theta[-4:], 0) - np.median(theta[:4], 0)), 1
                ).tolist(),
            )
        allstats.append(r)
    (out / "slip.json").write_text(json.dumps(allstats, indent=2))
    print(key, allstats, flush=True)


if __name__ == "__main__":
    measure(*sys.argv[1:])
