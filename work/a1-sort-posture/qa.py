"""Per-frame acceptance using native skinned faces, each recorded object and head-camera frustum."""

from baseline import freeze
from fit import *
from guard import correct
from grip import Surface
from refine import inspect

sys.path.insert(0, str(RUN / "a1-slim"))
from resolve import array_sha, apply
import ctypes, hashlib


def qa(k):
    dr = WORK / k
    cfg, seed_path = freeze(RUN, k)
    prior = dict(np.load(seed_path))
    d = dict(np.load(dr / "worker.npz"))
    mesh = read(dr / "route.json").get("display", {})
    model = make_model(
        k, d, mesh_mode=mesh.get("ego_mesh"), sleeve_start=mesh.get("sleeve_start")
    )
    L, f, ss, kind, tab, top, z, vs, vk, bone = model
    h = Rig(RUN)
    g = h.fk(d["local"], d["world_transform"])
    old = h.fk(prior["local"], prior["world_transform"])
    n = len(g)
    planes = np.vstack(([0, 0, 1, -top], -tab))
    Ts = z["T_camera_cv_from_world"]
    Ks = z["K_fx_fy_cx_cy"]
    events = cfg["interaction_windows"]
    effects = {}
    cad = {}
    for e in events:
        name = e["object"]
        m = np.load(RUN / "a1-sort-grasps/profiles" / k / (name + ".npz"))
        cad[name] = (Surface(m["tri"]), np.linalg.inv(m["T"]))
    fun = ctypes.CDLL(str(WORK / "clip.so")).check
    array = np.ctypeslib.ndpointer
    fun.argtypes = [
        array("f8", flags="C_CONTIGUOUS"),
        array("f8", flags="C_CONTIGUOUS"),
        ctypes.c_int,
        array("i4"),
        array("i4"),
        array("i4"),
        array("f8"),
        ctypes.c_int,
        ctypes.c_double,
        array("f8"),
        array("f8"),
    ]
    rows = []
    disps = []
    base_rows = np.load(dr / "before.npy")
    for i, G in enumerate(g):
        v = np.ascontiguousarray(L @ G[:, :3, :].transpose(0, 2, 1).reshape(-1, 3))
        u = correct(v, f, planes, 0.0004)
        dis = np.linalg.norm(v - u, axis=1)
        disps.append([dis.max(), dis[vk == 0].max()])
        C = Ts[i]
        p = np.ascontiguousarray(u @ C[:3, :3].T + C[:3, 3])
        fx, fy, cx, cy = Ks[i]
        fr = np.array(
            [
                [fx, 0, cx, 0],
                [-fx, 0, 640 - cx, 0],
                [0, fy, cy, 0],
                [0, -fy, 360 - cy, 0],
                [0, 0, 1, 0],
            ],
            dtype="d",
        )
        row = np.ones((3, 5)) * 5
        fun(u, p, len(f), f, ss, kind, tab, len(tab), top, fr, row)
        rows.append(row)
        for e in events:
            if not e["start"] <= i < e["end_exclusive"]:
                continue
            name = e["object"]
            surf, inv = cad[name]
            si = "LR".index(e["side"])
            group = (vs == si) & (vk == 0)
            p = u[group] @ inv[i, :3, :3].T + inv[i, :3, 3]
            bn = bone[group]
            sd = surf.sdf(p) * 1000
            pads = [
                float(np.abs(sd[bn == e["side"] + "_" + finger + "3"]).min())
                for finger in ("Thumb", "Index", "Mid", "Ring", "Pinky")
            ]
            sub = old[i, h.idx(e["side"] + "_Hand")]
            cur = g[i, h.idx(e["side"] + "_Hand")]
            effects.setdefault(name, []).append(
                [
                    i,
                    max(0, -sd.min()),
                    *pads,
                    np.linalg.norm(sub[:3, 3] - cur[:3, 3]) * 1000,
                    geo(sub[:3, :3].T @ cur[:3, :3]),
                ]
            )
    a = np.array(rows)
    dis = np.array(disps)
    rep = dict(
        frames=n,
        table_min_mm=float(a[:, :, 0].min() * 1000),
        old_table_min_mm=float(base_rows[:, :, 0].min() * 1000),
        frames_intersecting_table=int((a[:, :, 0].min(1) < 0).sum()),
        closest_surface_in_view_mm=float(a[:, :, 1:4].min() * 1000),
        old_closest_surface_in_view_mm=float(base_rows[:, :, 1:4].min() * 1000),
        peak_skin_or_sleeve_offset_mm=float(dis[:, 0].max() * 1000),
        peak_hand_offset_mm=float(dis[:, 1].max() * 1000),
        idle={},
        grips={},
    )
    for si, s in enumerate("LR"):
        wait = envelope(np.arange(n), events, k, s) == 0
        rep["idle"][s] = dict(
            frames=int(wait.sum()),
            hand_in_view=int((a[wait, si, 1] < 5).sum()),
            forearm_in_view=int((a[wait, si, 2] < 5).sum()),
            before_hand_in_view=int((base_rows[wait, si, 1] < 5).sum()),
        )
    for name, v in effects.items():
        v = np.array(v)
        opp = (v[:, 2] < 4.5) & ((v[:, 3:7] < 4.5).sum(1) >= 2)
        rep["grips"][name] = dict(
            frames=len(v),
            opposed_within_4p5mm=int(opp.sum()),
            max_distal_penetration_mm=float(v[:, 1].max()),
            max_wrist_center_drift_mm=float(v[:, -2].max()),
            max_wrist_orientation_drift_deg=float(v[:, -1].max()),
        )
    write(dr / "posture-check.json", rep)
    np.savez_compressed(
        dr / "mesh-by-frame.npz",
        surface=a,
        displacement=dis,
        **{k: np.array(v) for k, v in effects.items()}
    )
    src = read(RUN / "a1-recorded-camera/tasks" / k / "input.json")
    seed = dict(np.load(src["worker"]))
    check = inspect(
        h,
        RUN,
        k,
        d,
        h.fk(seed["local"], seed["world_transform"]),
        z["timestamp_s"],
        src,
    )
    dg = hashlib.sha256((dr / "worker.npz").read_bytes()).hexdigest()
    check.update(
        sha256=dg,
        source_sha256=src["worker_sha256"],
        method=read(dr / "recipe.json")["method"],
    )
    write(dr / "check.json", check)
    write(
        dr / "axes.json",
        dict(
            worker=dg, before=evaluate(h, seed["local"]), after=evaluate(h, d["local"])
        ),
    )
    sh = {}
    wr = {}
    for s in "LR":
        ang = abs(humeral(h, d["local"], s))
        sh[s] = dict(
            peak_deg=float(ang.max()),
            over_90_frames=int((ang > 90).sum()),
            frame=int(ang.argmax()),
        )
        R = g[:, h.idx(s + "_Hand"), :3, :3]
        wr[s] = dict(
            world_step_deg=float(geo(R[:-1].swapaxes(1, 2) @ R[1:]).max()),
            world_half_second_deg=float(geo(R[:-15].swapaxes(1, 2) @ R[15:]).max()),
        )
    write(dr / "shoulders.json", sh)
    write(dr / "wrist.json", wr)
    changed = np.flatnonzero((seed["local"] != d["local"]).any(axis=(0, 2, 3)))
    out = dr / "ik-parameters.npz"
    np.savez_compressed(
        out, joint_indices=changed, fitted_transforms=d["local"][:, changed]
    )
    got = apply(seed, np.load(out))
    assert all(np.array_equal(got[n], d[n]) for n in got)
    write(
        dr / "fitted.json",
        dict(
            file=out.name,
            sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
            result_arrays={n: array_sha(v) for n, v in got.items()},
            native_joint_indices=changed.tolist(),
        ),
    )
    print(k, rep, sh, wr, flush=True)


if __name__ == "__main__":
    qa(sys.argv[1])
