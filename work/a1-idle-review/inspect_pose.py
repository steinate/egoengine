"""Compare the old and new surface distances, contact transforms, and arm motion."""

from solve import *
from joints import geo
from contact import skin_points
from scipy.spatial import ConvexHull
from pxr import Usd, UsdGeom
from extract_mesh import triangles


def table(m):
    if m.get("layout"):
        meta = read(Path(m["layout"]) / "fit.json")
        points = np.array(meta.get("table_corners", []))
        if len(points) == 4:
            return ConvexHull(points[:, :2]).equations, points[:, 2].max()
    stage = Usd.Stage.Open(m["stage"])
    p = stage.GetPrimAtPath("/World/table")
    if not p:
        p = stage.GetPrimAtPath("/World/Table")
    if not p:
        return None
    mat = np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T
    verts = triangles(p).reshape(-1, 3) @ mat[:3, :3].T + mat[:3, 3]
    top = verts[:, 2].max()
    return ConvexHull(verts[verts[:, 2] > top - 0.004, :2]).equations, top


def inspect(k):
    dr = root / "accepted" / k
    if not dr.exists():
        dr = root / "final" / k
    if not (dr / "worker.npz").exists():
        return
    cfg = read(reg / k / "config.json")
    qa = read(dr / "idle.json")
    h = Rig(run)
    m = cfg["views"][cfg["default_view"]]["input"]
    surface = table(m)
    base = dict(np.load(reg / k / "worker.npz"))
    now = dict(np.load(dr / "worker.npz"))
    n = len(now["local"])
    source = dict(np.load(run / "a1-front-review/seeds" / k / "pre-ik-worker.npz"))
    old, new, pre = [h.fk(v["local"], v["world_transform"]) for v in (base, now, source)]
    assert np.array_equal(old[:, h.idx("Head")], new[:, h.idx("Head")])
    wrist = {}
    stats = {}
    landmarks = {}
    shoulders = {}
    for s in "LR":
        side = qa["sides"][s]
        hold = np.zeros(n, bool)
        park = np.zeros(n, bool)
        trans = np.zeros(n, bool)
        for b, z in side["contacts"]:
            hold[b:z] = True
        for b, z in side["parked"]:
            park[b:z] = True
        for b, z in side["transition"]:
            trans[b:z] = True
        j = h.idx(s + "_Hand")
        R = new[:, j, :3, :3]
        wrist[s] = dict(
            world_step_deg=float(geo(R[:-1].swapaxes(1, 2) @ R[1:]).max()),
            world_half_second_deg=float(geo(R[:-15].swapaxes(1, 2) @ R[15:]).max()),
        )
        hh = abs(humeral(h, now["local"], s))
        shoulders[s] = dict(
            peak_deg=float(hh.max()), frame=int(hh.argmax()), over_90_frames=int(sum(hh > 90))
        )
        bones = [
            i
            for i, name in enumerate(h.names)
            if name.startswith(s + "_")
            and any(
                x in name
                for x in (
                    "Forearm",
                    "Hand",
                    "Upperarm",
                    "Thumb",
                    "Index",
                    "Mid",
                    "Ring",
                    "Pinky",
                    "Clavicle",
                )
            )
        ]
        assert np.array_equal(new[hold][:, bones], old[hold][:, bones]), (k, s)
        dist = np.linalg.norm(skin_points(run, s, new) - skin_points(run, s, pre), axis=-1) * 1000
        landmarks[s] = dict(
            p95_mm=float(np.percentile(dist, 95)),
            max_mm=float(dist.max()),
            hold_p95_mm=float(np.percentile(dist[hold], 95)) if hold.any() else 0.0,
            hold_max_mm=float(dist[hold].max()) if hold.any() else 0.0,
            contact_frames=int(hold.sum()),
        )
        L = sparse.load_npz(root / (s + ".npz"))

        def clearance(v, idx):
            eq, top = surface
            Q = v[idx, :, :3, :].transpose(0, 1, 3, 2).reshape(len(idx), -1, 3)
            arr = []
            for G in Q:
                V = L @ G
                gap = np.maximum((V[:, :2] @ eq[:, :2].T + eq[:, 2]).max(1), V[:, 2] - top)
                arr.append(float(gap.min() * 1000))
            return np.array(arr)

        idx = np.flatnonzero(park | trans)
        stats[s] = {"parked_frames": int(park.sum()), "transition_frames": int(trans.sum())}
        if surface is not None and len(idx):
            curr = clearance(new, idx)
            orig = clearance(old, idx)
            for name, ms in [("park", park[idx]), ("transition", trans[idx])]:
                if not ms.any():
                    continue
                stats[s][name] = dict(
                    min_mm=float(curr[ms].min()),
                    prior_min_mm=float(orig[ms].min()),
                    new_intrusion_frames=int(np.sum((curr[ms] < -2) & (curr[ms] < orig[ms] - 2))),
                    worst_new_mm=float(np.minimum((curr[ms] - np.minimum(orig[ms], 0)).min(), 0)),
                )
        if park.any():
            shoulder = new[park, h.idx(s + "_Upperarm"), :3, 3]
            w = new[park, j, :3, 3]
            stats[s]["min_shoulder_to_wrist_drop_m"] = float((shoulder[:, 2] - w[:, 2]).min())
    scores, worst = measure(h, now["local"], np.arange(n) / 30)
    write(
        dr / "physical.json",
        dict(
            wrist=wrist,
            sides=stats,
            table_available=surface is not None,
            shoulders=shoulders,
            landmarks=landmarks,
            scores=scores.round(3).tolist(),
            worst_frames=worst.tolist(),
        ),
    )


if __name__ == "__main__":
    for k in sys.argv[1:]:
        inspect(k)
