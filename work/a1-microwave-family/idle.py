from common import *
from joints import exp, logrot
from replan import euler, axis, D
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom
from contact import skin_points


def park(k, src, variant="P"):
    cfg = config(k)
    side = door_event(cfg)["side"][0].upper()
    idle = "L" if side == "R" else "R"
    assert not any(e["side"][0].upper() == idle for e in cfg["interaction_windows"])
    inp = ROOT / "trials" / src / k
    d = dict(np.load(inp / "worker.npz"))
    l = d["local"]
    h = Rig(RUN)
    g = h.fk(l, d["world_transform"])
    js = [h.idx(idle + "_" + a) for a in ("Clavicle", "Upperarm", "Forearm", "Hand")]
    selected = np.linspace(0, len(l) - 1, 7).astype(int)
    gs = g[selected]
    parent = gs[:, h.parents[js[0]]]
    r = h.rest[js, :3, :3]
    link = l[selected][:, js, :, :][:, :, :3, 3]
    a = np.load(REG / k / "views/tasks/extrinsics.npz")
    C = a["T_camera_cv_from_world"][selected]
    K = a["K_fx_fy_cx_cy"][selected]
    cam = a["T_world_from_camera_cv"][selected, :3, 3]
    stage = Usd.Stage.Open(cfg["views"]["tasks"]["input"]["stage"])
    table = (
        UsdGeom.BBoxCache(0, ["default", "render"])
        .ComputeWorldBound(stage.GetPrimAtPath("/World/Table"))
        .ComputeAlignedRange()
    )
    low = np.array(table.GetMin())
    high = np.array(table.GetMax())
    points = skin_points(RUN, idle, gs, slice(None))
    w0 = gs[:, js[-1]]
    cloud = (points - w0[:, None, :3, 3]) @ w0[:, :3, :3]
    cloud = cloud[:, ::28]
    S = gs[:, js[1], :3, 3]
    lat = gs[:, h.idx("R_Upperarm"), :3, 3] - gs[:, h.idx("L_Upperarm"), :3, 3]
    lat[:, 2] = 0
    lat /= np.linalg.norm(lat, axis=1, keepdims=True)
    lat *= 1 if idle == "R" else -1
    restR = r.transpose(0, 2, 1) @ l[0, js, :3, :3]
    old = np.r_[
        euler(restR[0], "XZY")[:2],
        logrot(restR[1]),
        euler(restR[2], "XYZ")[:2],
        euler(restR[3], "YXZ"),
    ]
    lo = np.array([-10, -24, -148, -148, -148, 5, -65, -30, -17, -32]) * D
    hi = np.array([33, 24, 148, 148, 148, 131, 65, 30, 17, 32]) * D
    bone = h.rest[js[2], :3, 3].copy()
    bone /= np.linalg.norm(bone)

    def fk(q):
        m = np.stack(
            [
                axis(0, q[0]) @ axis(2, q[1]),
                exp(q[2:5]),
                axis(0, q[5]) @ axis(1, q[6]),
                axis(1, q[7]) @ axis(0, q[8]) @ axis(2, q[9]),
            ]
        )
        p = parent[:, :3, 3]
        R = parent[:, :3, :3]
        j = []
        for i in range(4):
            p = p + (R @ link[:, i, :, None])[:, :, 0]
            R = R @ r[i] @ m[i]
            j.append(p)
        return m, j, R

    def fun(q):
        m, (_, s, el, w), R = fk(q)
        palm = w[:, None] + cloud @ R.transpose(0, 2, 1)
        body = np.stack(
            [s * (1 - u) + el * u for u in np.linspace(0.15, 1, 6)]
            + [el * (1 - u) + w * u for u in np.linspace(0, 1, 7)],
            1,
        )
        pts = np.concatenate([body, palm], 1)
        rad = np.r_[np.full(6, 0.090), np.full(7, 0.063), np.full(palm.shape[1], 0.013)]
        cv = pts @ C[:, :3, :3].transpose(0, 2, 1) + C[:, None, :3, 3]
        x, y, z = cv.transpose(2, 0, 1)
        outside = np.maximum.reduce(
            [
                -z,
                -x - z * (K[:, 2] / K[:, 0])[:, None],
                x - z * ((640 - K[:, 2]) / K[:, 0])[:, None],
                -y - z * (K[:, 3] / K[:, 1])[:, None],
                y - z * ((360 - K[:, 3]) / K[:, 1])[:, None],
            ]
        )
        danger = np.maximum(rad[None] + 0.017 - outside, 0)
        down = np.minimum.reduce(
            [
                pts[:, :, 0] - low[0],
                high[0] - pts[:, :, 0],
                pts[:, :, 1] - low[1],
                high[1] - pts[:, :, 1],
                high[2] - pts[:, :, 2],
            ]
        )
        sh = Rotation.from_matrix(m[1]).as_quat()
        tw = abs((2 * np.arctan2(sh[:3] @ bone, sh[3]) + np.pi) % (2 * np.pi) - np.pi)
        return np.r_[
            danger.ravel() * 1.5,
            danger.max(1) * 4,
            np.maximum(rad[None] + down + 0.003, 0).ravel() * 2,
            (w - s - lat * 0.10 - np.array([0, -0.10, -0.33])).ravel() * 0.23,
            np.maximum(-((el - s) * lat).sum(1), 0) * 0.8,
            np.maximum(tw - 62 * D, 0),
            np.maximum(np.linalg.norm(q[2:5]) - 145 * D, 0),
            q * 0.003,
        ]

    rng = np.random.default_rng(129)
    best = None
    for start in [old] + [old + rng.normal(0, 0.55, 10) for _ in range(8)]:
        x = least_squares(
            fun, start.clip(lo + 1e-5, hi - 1e-5), bounds=(lo, hi), max_nfev=140
        )
        score = np.linalg.norm(fun(x.x))
        best = (score, x.x) if best is None or best[0] > score else best
    q = best[1]
    l[:, js, :3, :3] = r @ fk(q)[0]
    dst = ROOT / "trials" / variant / k
    dst.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dst / "worker.npz", **d)
    rec = read(inp / "recipe.json")
    rec.update(
        variant=variant,
        parent_trial=src,
        idle_side=idle,
        idle_parameters=q.tolist(),
        parent_sha256=digest(inp / "worker.npz"),
    )
    write(dst / "recipe.json", rec)


if __name__ == "__main__":
    park(*sys.argv[1:])
