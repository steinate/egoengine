"""Lift the free hand clear of the table edge on the approach, before surface contact."""

from baseline import freeze
from route import *


def polish(k):
    dr = WORK / k
    d = dict(np.load(dr / "worker.npz"))
    cfg, _ = freeze(RUN, k)
    h = Rig(RUN)
    m = make_model(k, d)
    L, faces, fs, ty, tab, top, z, vs, vk, *_ = m
    report = np.load(dr / "mesh-by-frame.npz")
    aa = np.load(dr / "fit.npy")
    bad = report["displacement"][:, 1] > 0.0008
    recipe = read(dr / "route.json")
    l = d["local"]
    world = d["world_transform"]
    fr = np.arange(len(l))
    allpars = []
    for b, e in np.where(np.diff(np.r_[False, bad, False]))[0].reshape(-1, 2):
        side = int(aa[b:e, :, 0].min(0)[:2].argmin())
        s = "LR"[side]
        j = h.idx(s + "_Upperarm")
        wrist = h.idx(s + "_Hand")
        dfr = np.arange(max(0, b - 19), min(len(l), e + 19))
        assert all(
            e0["side"] != s or e0["end_exclusive"] <= dfr[0] or e0["start"] > dfr[-1]
            for e0 in cfg["interaction_windows"]
        )
        g = h.fk(l[dfr], world)
        w = smooth((dfr - dfr[0]) / 15) * smooth((dfr[-1] - dfr) / 15)
        axis = np.cross(g[:, wrist, :3, 3] - g[:, j, :3, 3], [0.0, 0.0, 1.0])
        axis /= np.maximum(1e-6, np.linalg.norm(axis, axis=1)[:, None])
        par = g[:, h.parents[j], :3, :3]
        orig = l[dfr, j, :3, :3].copy()
        mesh = L[(vs == side) & (vk == 0)]
        best = None
        for angle in (1, 2, 3, 4, 6, 8, 10, 14, 18):
            q = par.swapaxes(1, 2) @ exp(axis * (w * deg(angle))[:, None]) @ par @ orig
            cur = l.copy()
            cur[dfr, j, :3, :3] = q
            gg = h.fk(cur[dfr], world)
            verts = np.stack(
                [mesh @ G[:, :3, :].transpose(0, 2, 1).reshape(-1, 3) for G in gg]
            )
            dep = (
                np.minimum(
                    (verts @ tab[:, :3].T + tab[:, 3]).min(-1),
                    top + 0.001 - verts[:, :, 2],
                ).max()
                * 1000
            )
            lim = max(
                0,
                (measure(h, cur, z["timestamp_s"])[0] - h.cap).max(),
                abs(humeral(h, cur, s)).max() - 90,
            )
            ww = gg[:, wrist, :3, :3]
            speed = geo(ww[:-1].swapaxes(1, 2) @ ww[1:]).max()
            score = (
                max(0, dep) * 180
                + lim * 1500
                + max(0, speed - 6.9) * 800
                + angle * 0.02
            )
            if best is None or score < best[0]:
                best = (score, q, angle, float(dep), float(lim))
        l[dfr, j, :3, :3] = best[1]
        allpars.append(
            dict(
                side=s,
                interval=[int(b), int(e)],
                angle_deg=best[2],
                depth_mm=best[3],
                limit=best[4],
            )
        )
    recipe["free_hand_edge_lift"] = allpars
    write(dr / "route.json", recipe)
    np.savez_compressed(dr / "worker.npz", **d)
    print(allpars, flush=True)


if __name__ == "__main__":
    polish(sys.argv[1])
