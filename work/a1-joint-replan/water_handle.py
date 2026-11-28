"""Solve a wrap around the vertical outer bar on the right-hand watering can."""

from pathlib import Path
import sys, numpy as np, hashlib, torch
from torch.nn.functional import relu
from scipy.spatial import cKDTree
from joints import Rig, read, write, measure
from replan import D, euler
from verify import Geometry, windows, run_check
from refine import inspect
from humeral_bound import project_shoulder
from polish import restore
from joint_axes import evaluate
from shoulder import humeral


def fit(run, root, k):
    from quality import Human, ArmSkin, tensor
    from solve_hoi import rotation

    rig = Rig(run)
    h = Human()
    m = read(run / "a1-recorded-camera/tasks" / k / "input.json")
    src = np.load(m["worker"])
    d = dict(np.load(root / "final" / k / "worker.npz"))
    w = d["world_transform"]
    ref = rig.fk(src["local"], src["world_transform"])
    arm = ArmSkin(h, "R", d["local"], w, True)
    t = np.load(run / "a1-recorded-camera/tasks" / k / "extrinsics.npz")["timestamp_s"]
    n = len(t)
    ix = np.arange(n)
    ev = windows(m)[0]
    b = ev["begin"]
    end = ev["end"]
    _, (tri, T) = Geometry(run, m).get(ev)
    mat = T[b]
    tri = tri @ mat[:3, :3].T + mat[:3, 3]
    xf = T @ np.linalg.inv(mat)
    X = tensor(xf)
    inv = tensor(np.linalg.inv(xf))
    pts = np.unique(np.round(tri.reshape(-1, 3), 6), axis=0)
    C = np.median(pts, axis=0)
    anchor = np.array(ev["local_contact"]) @ mat[:3, :3].T + mat[:3, 3]
    u = anchor - C
    u[2] = 0.0
    u /= np.linalg.norm(u)
    v = np.cross([0, 0, 1.0], u)
    B = np.stack([u, v, [0, 0, 1.0]], axis=1)
    A = (tri - C) @ B
    far = A[:, :, 0].max()
    sel = A[:, :, 0].min(1) > far - 0.032
    bar = A[sel]
    rng = np.random.default_rng(500)
    area = np.linalg.norm(
        np.cross(bar[:, 1] - bar[:, 0], bar[:, 2] - bar[:, 0]), axis=1
    )
    idx = rng.choice(len(bar), 40000, p=area / area.sum())
    q = rng.random((len(idx), 2))
    q[q.sum(1) > 1] = 1 - q[q.sum(1) > 1]
    samples = (
        bar[idx, 0]
        + q[:, 0, None] * (bar[idx, 1] - bar[idx, 0])
        + q[:, 1, None] * (bar[idx, 2] - bar[idx, 0])
    )
    h0, h1 = np.quantile(samples[:, 2], [0.01, 0.99])
    mid = (h0 + h1) / 2
    belt = samples[abs(samples[:, 2] - mid) < 0.015]
    lo = belt.min(0)
    hi = belt.max(0)
    c = (lo + hi) * 0.5
    c[2] = mid
    pose, _ = arm.vertices([int((b + end) / 2)], coef=arm.coeff[:, :5])
    mx = np.linalg.inv(xf[(b + end) // 2])
    p = (pose[0].cpu().numpy() @ mx[:3, :3].T + mx[:3, 3] - C) @ B
    direction = p[0, :2] - p[1:, :2].mean(0)
    angle = np.arctan2(*direction[::-1])
    hand_order = np.sign(np.cross(direction, p[1, :2] - p[-1, :2])) or 1
    goals = []
    for j, (az, hz) in enumerate(
        zip([0, 145, 168, 188, 207], [0.003, 0.022, 0.01, -0.003, -0.016])
    ):
        a = angle + hand_order * az * D
        vec = np.array([np.cos(a), np.sin(a)])
        z = mid + hz
        sl = samples[np.abs(samples[:, 2] - z) < 0.002]
        rk = (sl[:, :2] - c[:2]) @ vec
        patch = sl[rk > np.quantile(rk, 0.965)].mean(0)
        patch[:2] += 0.0006 * vec
        goals.append(patch @ B.T + C)
    anchor = tensor(np.asarray(goals))
    target = anchor[None] @ X[:, :3, :3].transpose(1, 2) + X[:, None, :3, 3]
    phase = tensor(
        np.clip((ix - b + 24) / 24, 0, 1) * np.clip((end + 15 - ix) / 15, 0, 1)
    )
    ref_p, _ = arm.vertices(coef=arm.coeff[:, :5])
    goal = phase[:, None, None] * target + (1 - phase[:, None, None]) * ref_p
    Q = arm.params()
    fe = euler(arm.rest[2].cpu().numpy().T @ d["local"][:, arm.js[2], :3, :3], "XYZ")
    Q[:, 5] = tensor(fe[:, 0])
    start = torch.cat([Q, tensor(fe[:, 1, None])], 1)
    z = start.detach().clone().requires_grad_()
    loq = tensor(
        np.r_[
            [-10, -24],
            [-155] * 3,
            3,
            -45,
            -21,
            -41,
            [-55, -69, -55, -3, -3],
            np.tile([-20, -4, -3], 4),
            -81,
        ]
        * D
    )
    hiq = tensor(
        np.r_[
            [38, 24],
            [155] * 3,
            143,
            45,
            21,
            41,
            [55, 69, 82, 100, 82],
            np.tile([20, 94, 100], 4),
            81,
        ]
        * D
    )
    bone = rig.rest[arm.js[2], :3, 3]
    bone = tensor(bone / np.linalg.norm(bone))
    make = arm.rotations

    def bound(q):
        q = q.clamp(loq, hiq)
        cl = q[:, :2]
        sh = q[:, 2:5]
        sh = sh / (sh.norm(dim=1, keepdim=True) / (154.9 * D)).clamp_min(1)
        sh = project_shoulder(sh, bone, 89.6 * D)
        return torch.cat(
            [
                cl / (cl.norm(dim=1, keepdim=True) / (42.9 * D)).clamp_min(1),
                sh,
                q[:, 5:],
            ],
            1,
        )

    def rots(q):
        R = make(q[:, :26])
        roll = torch.zeros_like(q[:, :3])
        roll[:, 1] = q[:, 26]
        o = R.clone()
        o[:, 2] = R[:, 2] @ rotation(roll)
        return o

    arm.rotations = rots
    wi = arm.ids[arm.js[3]]
    b0 = tensor(B)
    c0 = tensor(C)
    midbar = tensor(c)
    half = tensor(np.maximum((hi - lo) / 2, 0.0005))
    half[2] = float((h1 - h0) * 0.48)

    def barfield(x):
        dx = (x - inv.new_tensor(0)) @ inv[:, :3, :3].transpose(1, 2) + inv[
            :, None, :3, 3
        ]
        p = (dx - c0) @ b0 - midbar
        g = p.abs() - half
        return relu(g).norm(dim=2) + g.amax(2).clamp(max=0)

    counts = len(arm.dom)
    caps = tensor(rig.cap[arm.js] * D)
    opt = torch.optim.Adam([z], lr=0.013)
    cols = np.arange(5)
    for i in range(1350):
        q = bound(z)
        if i % 95 == 0:
            with torch.no_grad():
                allps, _ = arm.vertices(ix, q)
                ds = barfield(allps)
                witness = (
                    ds.topk(8, dim=1, largest=False).indices.unique().cpu().numpy()
                )
                cols = np.unique(np.r_[np.arange(5), witness, np.arange(5, counts, 17)])
                cf = arm.coeff[:, cols].contiguous()
        if i in (760, 1100, 1250):
            opt.param_groups[0]["lr"] *= 0.5
        pts, g = arm.vertices(ix, q, cf)
        err = (pts[:, :5] - goal).norm(dim=2)
        loss = 1900 * err.square().mean() + 270 * err.square().amax()
        pen = relu(-0.0012 - barfield(pts)) * phase[:, None]
        loss += 2900 * pen.amax(1).square().mean() + 800 * pen.square().amax()
        rr = rots(q)
        wr = g[:, wi, :3, :3]
        for lag, col, cap in [(1, 1, 6.6), (15, 2, 68)]:
            raw = (rr[lag:] - rr[:-lag]).square().sum((-1, -2)).clamp_min(1e-12).sqrt()
            viol = relu(raw - 2 * 2**0.5 * torch.sin(caps[:, col] * 0.48))
            loss += 15 * viol.square().amax() + 7 * viol.square().mean()
            ww = (wr[lag:] - wr[:-lag]).square().sum((1, 2)).clamp_min(1e-12).sqrt()
            loss += 22 * relu(ww - 2 * 2**0.5 * np.sin(cap * D / 2)).square().amax()
        loss += (
            0.004 * (q - start).square().mean()
            + 0.3 * torch.diff(q, dim=0).square().mean()
            + 0.8 * torch.diff(q, n=2, dim=0).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    d["local"][:, arm.js, :3, :3] = rots(bound(z)).detach().cpu().numpy()
    sc, _ = measure(rig, d["local"], t)
    ax = evaluate(rig, d["local"])
    restore(
        rig,
        d["local"],
        "R",
        {i for i, g in enumerate(sc) if (g > rig.cap[i] + 0.045).any()}
        | {rig.idx(j) for j, v in ax.items() if v["max_excess_deg"] > 0.09},
    )
    out = root / "handle/final" / k
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "worker.npz", **d)
    ck = inspect(rig, run, k, d, ref, t, m)
    ck.update(
        method="pinch and wrap around registered outer watering handle",
        source_sha256=m["worker_sha256"],
        sha256=hashlib.sha256((out / "worker.npz").read_bytes()).hexdigest(),
    )
    write(out / "check.json", ck)
    run_check(run, root / "handle", k)
    np.savez_compressed(
        out / "targets.npz",
        tri=tri[sel],
        X=xf,
        center=C,
        basis=B,
        targets=anchor.cpu().numpy(),
        half=half.cpu().numpy(),
        midbar=c,
    )


if __name__ == "__main__":
    run = Path(sys.argv[1])
    sys.path.insert(0, str(run / "a1-hoi-quality"))
    fit(run, run / "a1-joint-replan", "watering_plants_right_arm")
