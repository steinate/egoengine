from common import *
from field import Panel
from contact import skin_points
from shoulder import humeral
from joints import geo
from joint_axes import evaluate


def inspect(k, tag):
    cfg = config(k)
    dr = ROOT / "profiles" / k
    p = read(dr / "patch.json")
    original_goal = np.array(p["surface_targets"])
    p = (
        p
        if tag == "before"
        else read(ROOT / "trials" / tag / k / "recipe.json")["patch"]
    )
    s = p["side"]
    begin, end = p["window"]
    slots = p["slots"]
    goal = np.array(p["surface_targets"])
    f = np.load(dr / "model.npz")
    T = f["T"]
    inv = np.linalg.inv(T)
    panel = Panel(dr)
    path = (
        REG / k / "worker.npz"
        if tag == "before"
        else ROOT / "trials" / tag / k / "worker.npz"
    )
    d = np.load(path)
    h = Rig(RUN)
    g = h.fk(d["local"], d["world_transform"])
    m = np.load(RUN / "a1-joint-replan" / ("skin-" + s + ".npz"))
    hpos = g[:, h.idx(s + "_Hand"), :3, 3]
    head = (g[:, h.idx("R_Upperarm"), :3, 3] + g[:, h.idx("L_Upperarm"), :3, 3]) * 0.5
    lat = g[:, h.idx("R_Upperarm"), :3, 3] - g[:, h.idx("L_Upperarm"), :3, 3]
    lat[:, 2] = 0
    lat /= np.linalg.norm(lat, axis=1, keepdims=True)
    lat *= 1 if s == "R" else -1
    elbow = g[:, h.idx(s + "_Forearm"), :3, 3]
    wrot = g[:, h.idx(s + "_Hand"), :3, :3]
    steps = geo(wrot[1:] @ wrot[:-1].transpose(0, 2, 1))
    span = geo(wrot[15:] @ wrot[:-15].transpose(0, 2, 1))
    import open3d as o3

    tri = f["tri"]
    if p["kind"] == "handle":
        tri = tri[tri[:, :, 1].mean(1) > p["mesh_size"][1] * 0.5]
    verts = np.ascontiguousarray(tri.reshape(-1, 3), dtype="f")
    tree = o3.t.geometry.RaycastingScene(nthreads=1)
    tree.add_triangles(verts, np.arange(len(verts), dtype="uint32").reshape(-1, 3))
    cameras = {
        v: dict(np.load(REG / k / "views" / v / "extrinsics.npz")) for v in cfg["views"]
    }
    framed = {v: [] for v in cameras}
    depths = []
    hit = []
    errors = []
    surface = goal.copy()
    sgn = np.array([1, -1, -1]) if p["kind"] != "push" else np.ones(3)
    normals = np.array(p.get("outward_normals", np.stack([sgn * 0, sgn, sgn * 0], 1)))
    surface -= normals * (0.0012 if "outward_normals" in p else 0.0008)
    digits = ["Thumb", "Index", "Mid", "Ring", "Pinky"]
    dom = m["dom"]
    ids = [np.flatnonzero(dom == h.idx(s + "_" + digits[slot] + "3")) for slot in slots]
    for rows in np.array_split(np.arange(len(g)), max(1, len(g) // 15)):
        world = skin_points(RUN, s, g[rows], slice(None))
        xyz = world @ inv[rows, :3, :3].transpose(0, 2, 1) + inv[rows, None, :3, 3]
        dep = panel.depth(xyz)
        if p["kind"] == "handle":
            # The separated vertical handle is thin and occupies only the range between its mounts.
            top, back = (
                original_goal[:, 1].max() - 0.0008,
                original_goal[:, 1].min() + 0.0008,
            )
            radius = (top - back) / 2
            center = [np.median(original_goal[:, 0]), (top + back) / 2]
            cyl = radius - np.linalg.norm(xyz[:, :, :2] - center, axis=2)
            rod_depth = np.minimum.reduce(
                [
                    cyl,
                    xyz[:, :, 2] - 0.23 * p["mesh_size"][2],
                    0.76 * p["mesh_size"][2] - xyz[:, :, 2],
                ]
            )
            dep = np.maximum(dep, rod_depth)
        depths.extend(np.maximum(0, dep.max(1)).tolist())
        # Opposite digit pads must be outside their designated face, close to the same local patch.
        visible_digits = {v: [] for v in cameras}
        ds = []
        err = []
        for i, indices in enumerate(ids):
            pts = xyz[:, indices]
            delta = pts - surface[i]
            near = np.linalg.norm(delta[:, :, [0, 2]], axis=2) < 0.017
            face = delta @ normals[i]
            good = near & (face >= -0.002) & (face <= 0.0045)
            if p["kind"] == "handle":
                center = np.array([np.median(surface[:, 0]), surface[:, 1].mean()])
                near2 = (
                    abs(delta[:, :, :2] @ np.array([normals[i, 1], -normals[i, 0]]))
                    < 0.006
                )
                good &= near2
            if good.any():
                query = o3.core.Tensor(np.ascontiguousarray(pts[good], dtype="f"))
                good[good] = tree.compute_distance(query, nthreads=1).numpy() <= 0.0045
            for v, cam in cameras.items():
                C = cam["T_camera_cv_from_world"][rows]
                K = cam["K_fx_fy_cx_cy"][rows]
                cp = (
                    world[:, indices] @ C[:, :3, :3].transpose(0, 2, 1)
                    + C[:, None, :3, 3]
                )
                uv = cp[:, :, :2] / cp[:, :, 2:] * K[:, None, :2] + K[:, None, 2:]
                interior = (np.concatenate([uv, [640, 360] - uv], 2).min(2) >= 12) & (
                    cp[:, :, 2] > 0
                )
                visible_digits[v].append((good & interior).any(1))
            ds.append(good.any(1))
            err.append(np.linalg.norm(xyz[:, slots[i]] - goal[i], axis=1))
        for v in cameras:
            framed[v].extend(np.stack(visible_digits[v], 1))
        hit.extend(np.stack(ds, 1))
        errors.extend(np.stack(err, 1))
    hit = np.array(hit)[begin:end]
    ok = hit[:, 0] & hit[:, 1:].any(1) if p["kind"] != "push" else hit.sum(1) >= 2
    gap = np.diff(np.r_[-1, np.flatnonzero(ok), len(ok)]) - 1
    q = dict(
        longest_contact_gap_frames=int(gap.max()),
        key=k,
        side=s,
        kind=p["kind"],
        window=p["window"],
        frames=len(g),
        hold=end - begin,
        contact_frames=int(ok.sum()),
        contact_fraction=float(ok.mean()),
        per_digit=hit.sum(0).tolist(),
        peak_panel_or_rod_depth_mm=1000 * max(depths),
        held_p95_depth_mm=float(1000 * np.percentile(depths[begin:end], 95)),
        peak_pad_target_mm=float(1000 * np.max(np.array(errors)[begin:end])),
        elbow_lateral_min_cm=float(((elbow - head) * lat).sum(1).min() * 100),
        humeral_twist_deg=float(abs(humeral(h, d["local"], s)).max()),
        wrist_step_deg=float(max(steps)),
        wrist_half_second_deg=float(max(span)),
    )
    from joints import measure

    times = np.load(REG / k / "views" / cfg["default_view"] / "extrinsics.npz")[
        "timestamp_s"
    ]
    scores, _ = measure(h, d["local"], times)
    q["bad_joints"] = [
        h.names[j] for j in np.flatnonzero((scores > h.cap + 0.085).any(1))
    ]
    q["axes_excess_deg"] = max(
        x["max_excess_deg"] for x in evaluate(h, d["local"]).values()
    )
    q["framed_contacts"] = {}
    for v, values in framed.items():
        hits = np.array(values)[begin:end]
        verified = (
            hits[:, 0] & hits[:, 1:].any(1) if p["kind"] != "push" else hits.sum(1) >= 2
        )
        q["framed_contacts"][v] = float(verified.mean())
    dest = ROOT / "audit" / k
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / (tag + "-contact.json"), q)
    np.savez_compressed(
        dest / (tag + "-geometry.npz"),
        held_contacts=hit,
        **{"framed_" + v: np.array(values)[begin:end] for v, values in framed.items()},
        skin_depth_m=depths,
        local_target_error_m=errors,
    )


if __name__ == "__main__":
    for k in sys.argv[2:] or keys():
        inspect(k, sys.argv[1])
