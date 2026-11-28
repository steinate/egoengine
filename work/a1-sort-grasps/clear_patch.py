"""Choose a short, smooth collision-clear approach arc and a small carry clearance correction."""

from extract_mesh import *
from grip import Surface
from joints import geo
from scipy.spatial import ConvexHull
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
import hashlib, shutil

sys.path.insert(0, str(RUN / "a1-microwave-family"))
from clearance_path import translate


def solve(k):
    dr = ROOT / "final" / k
    file = dr / "worker.npz"
    bak = dr / "pre-clear.npz"
    if not bak.exists():
        shutil.copyfile(file, bak)
    d = dict(np.load(bak))
    h = Rig(RUN)
    r = read(dr / "recipe.json")
    cfg = read(ROOT / "seed" / k / "config.json")
    stage = Usd.Stage.Open(cfg["source_scene"])
    pr = stage.GetPrimAtPath("/World/table")
    xf = np.asarray(UsdGeom.Xformable(pr).ComputeLocalToWorldTransform(0)).T
    tab = triangles(pr).reshape(-1, 3) @ xf[:3, :3].T + xf[:3, 3]
    top = tab[:, 2].max()
    planes = ConvexHull(tab[tab[:, 2] > top - 0.004, :2]).equations
    corrections = []
    for e in r["events"]:
        if e["object"] != "pick_object_right":
            continue
        s = e["side"]
        m = np.load(ROOT / "profiles" / k / (e["object"] + ".npz"))
        surf = Surface(m["tri"])
        T = m["T"]
        inv = np.linalg.inv(T)
        b = e["start"]
        last = e["end_exclusive"]
        for mode in ("approach", "table"):
            full = h.fk(d["local"], d["world_transform"])
            a = b - 38 if mode == "approach" else b
            end = b + 1 if mode == "approach" else last
            # Bounded search in wrist space, with all 2,550 native skin samples retained.
            pp = skin_points(RUN, s, full[a:end], slice(None))

            def tabdep(p):
                side = (p[:, :, :2] @ planes[:, :2].T + planes[:, 2]).max(-1)
                return np.maximum(0, np.minimum(-side, top - p[:, :, 2])).max(1)

            def objdep(p, tt):
                iv = inv[tt]
                local = p @ iv[:, :3, :3].transpose(0, 2, 1) + iv[:, None, :3, 3]
                return np.maximum(0, -surf.sdf(local).min(1))

            ix = np.arange(a, end)
            initial = tabdep(pp) if mode == "table" else objdep(pp, ix)
            if initial.max() < 0.0028:
                continue
            bad = ix[initial > 0.0022]
            lo = max(a - 5, int(bad.min() - 15))
            hi = min(last + 6, int(bad.max() + 17))
            ii = np.arange(lo, hi)
            base = d["local"][ii].copy()
            g = full[ii]
            p = skin_points(RUN, s, g, slice(None))
            amp = gaussian_filter1d(np.isin(ii, bad).astype(float), 3.4)
            amp /= amp.max()
            if mode == "approach":
                amp *= np.clip((b - ii) / 3, 0, 1)
                amp[ii >= b] = 0
            dirs = [
                np.array([x, y, z], float)
                for x in (-1, 0, 1)
                for y in (-1, 0, 1)
                for z in (0, 1)
                if x or y or z
            ]
            candidates = []
            flags = ii < b if mode == "approach" else (ii >= b) & (ii < last)
            posed = p[:, ::7]
            ref = np.array([0, 0, 1])
            for direction in (
                dirs
                if mode == "approach"
                else [ref, np.array([0.4, 0, 1]), np.array([0.6, 0.6, 1])]
            ):
                for mm in (
                    [8, 14, 20, 28, 36, 48] if mode == "approach" else [1.5, 2.5, 4, 6]
                ):
                    off = direction / np.linalg.norm(direction) * mm * 0.001
                    pred = posed + amp[:, None, None] * off
                    dep = objdep(pred, ii)[flags].max() * 1000
                    table = tabdep(pred).max() * 1000
                    candidates.append(
                        (
                            max(0, dep - 1.5) * 3
                            + max(0, table - 1.8) * 3
                            + 0.025 * mm,
                            off,
                        )
                    )
            best = None
            for _, off in sorted(candidates, key=lambda v: v[0])[:9]:
                l = base.copy()
                shift = amp[:, None] * off
                translate(
                    h, l, g, s, np.broadcast_to(np.eye(4), (len(ii), 4, 4)), shift
                )
                gg = h.fk(l, d["world_transform"])
                pp = skin_points(RUN, s, gg, slice(None))
                dd = objdep(pp, ii)
                tb = tabdep(pp)
                joints = geo(l[1:, :, :3, :3] @ l[:-1, :, :3, :3].swapaxes(-1, -2))
                world = gg[:, h.idx(s + "_Hand"), :3, :3]
                v = geo(world[1:] @ world[:-1].transpose(0, 2, 1))
                score = (
                    4 * max(0, dd.max() * 1000 - 2.35)
                    + 4 * max(0, tb.max() * 1000 - 2.35)
                    + 25 * max(0, (joints - h.cap[:, 1]).max() - 0.02)
                    + 12 * max(0, v.max() - 6.85)
                    + np.linalg.norm(off) * 10
                )
                if best is None or score < best[0]:
                    best = (
                        score,
                        l,
                        off,
                        float(dd.max() * 1000),
                        float(tb.max() * 1000),
                        float(v.max()),
                    )
            print(
                k,
                mode,
                "before",
                initial.max() * 1000,
                "candidate",
                best[2:],
                flush=True,
            )
            if best[0] < max(0, initial.max() * 1000 - 2.35) * 4:
                d["local"][ii] = best[1]
                corrections.append(
                    dict(
                        phase=mode,
                        start=lo,
                        end_exclusive=hi,
                        world_offset_m=best[2].tolist(),
                        weight=amp.tolist(),
                    )
                )
    np.savez_compressed(file, **d)
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    r.update(clearance_offsets=corrections, motion_sha256=digest)
    write(dr / "recipe.json", r)
    dest = ROOT / "review/tasks" / k / "input.json"
    meta = read(dest)
    meta.update(worker=str(file), worker_sha256=digest)
    write(dest, meta)


if __name__ == "__main__":
    solve(sys.argv[1])
