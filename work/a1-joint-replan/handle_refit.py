"""Put real distal skin patches on opposite outward-facing sides of the handle."""

from pathlib import Path
import sys, numpy as np, hashlib, torch
from scipy.spatial import cKDTree
from torch.nn.functional import relu
from joints import Rig, read, write, measure
from refine import inspect
from verify import run_check, windows
from replan import D
from polish import restore
from joint_axes import evaluate


def solve(run):
    from quality import Human, ArmSkin, tensor

    k = "watering_plants_right_arm"
    root = run / "a1-joint-replan"
    dr = root / "handle/final" / k
    out = root / "wrap/final" / k
    out.mkdir(parents=True, exist_ok=True)
    geom = np.load(dr / "targets.npz")
    m = read(run / "a1-recorded-camera/tasks" / k / "input.json")
    d = dict(np.load(dr / "worker.npz"))
    src = np.load(m["worker"])
    rig = Rig(run)
    h = Human()
    arm = ArmSkin(h, "R", d["local"], d["world_transform"], True)
    ev = windows(m)[0]
    b, e = ev["begin"], ev["end"]
    n = len(d["local"])
    ids = np.arange(n)
    T = geom["X"]
    Ts = tensor(T)
    inv = tensor(np.linalg.inv(T))
    tri = geom["tri"]
    B = geom["basis"]
    c = geom["center"]
    mid = geom["midbar"]
    half = geom["half"]
    face = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(face, axis=-1)
    rng = np.random.default_rng(640)
    f = rng.choice(len(tri), 90000, p=area / area.sum())
    c2 = rng.random((len(f), 2))
    c2[c2.sum(1) > 1] = 1 - c2[c2.sum(1) > 1]
    face = face[f] / area[f, None]
    sf = (
        tri[f, 0]
        + c2[:, 0, None] * (tri[f, 1] - tri[f, 0])
        + c2[:, 1, None] * (tri[f, 2] - tri[f, 0])
    )
    box = (sf - c) @ B - mid
    fn = face @ B
    flip = (fn[:, :2] * box[:, :2]).sum(1) < 0
    fn[flip] *= -1
    face[flip] *= -1
    vec = ((geom["targets"][0] - c) @ B - mid)[:2]
    vec /= np.linalg.norm(vec)
    active = np.clip((ids - b + 18) / 18, 0, 1) * np.clip((e + 16 - ids) / 16, 0, 1)
    selpoints = []
    goals = []
    columns = set(range(5))
    weights = []
    original, _ = arm.vertices()
    o = original.detach().cpu().numpy()
    base = (o - T[:, None, :3, 3]) @ np.linalg.inv(T[:, :3, :3]).transpose(0, 2, 1)
    for i in (0, 1, 2):
        sel = (
            (abs(box[:, 2]) < half[2] * 0.72)
            & ((fn[:, :2] @ vec) * (1 if i == 0 else -1) > 0.52)
            & ((box[:, :2] @ vec) * (1 if i == 0 else -1) > 0)
        )
        tree = cKDTree(sf[sel])
        gp = np.flatnonzero(np.isin(arm.dom, arm.js[4 + 3 * i : 7 + 3 * i]))
        dist, ind = tree.query(base[:, gp])
        pos = np.argsort(dist, axis=1)[:, :7]
        skin = gp[pos]
        surface_id = np.take_along_axis(ind, pos, 1)
        tar = sf[sel][surface_id] + 0.00045 * face[sel][surface_id]
        world = tar @ T[:, :3, :3].transpose(0, 2, 1) + T[:, None, :3, 3]
        selpoints.append(skin)
        goals.append(tensor(world))
        columns.update(skin.flatten())
    start = arm.params()
    old = arm.body[:, arm.js, :3, :3]
    mk = arm.rotations
    r0 = mk(start)
    q = start.clone().requires_grad_()

    def make(v):
        r = old @ r0.transpose(-1, -2) @ mk(v)
        r[:, :3] = old[:, :3]
        return r

    arm.rotations = make
    lo = tensor(
        np.r_[[-45, -21, -41], [-55, -69, -55, -3, -3], np.tile([-20, -4, -3], 4)] * D
    )
    hi = tensor(
        np.r_[[45, 21, 41], [55, 69, 82, 100, 82], np.tile([20, 94, 100], 4)] * D
    )

    def field(p):
        x = (
            p @ inv[:, :3, :3].transpose(1, 2) + inv[:, None, :3, 3] - tensor(c)
        ) @ tensor(B) - tensor(mid)
        off = x.abs() - tensor(half)
        return relu(off).norm(dim=2) + off.amax(2).clamp(max=0)

    weight = tensor(active)
    opt = torch.optim.Adam([q], lr=0.006)
    world_i = arm.ids[arm.js[3]]
    caps = tensor(rig.cap[arm.js] * D)
    for it in range(1080):
        if it in (590, 865, 990):
            opt.param_groups[0]["lr"] *= 0.5
        v = torch.cat([start[:, :6], q[:, 6:].clamp(lo, hi)], 1)
        if it % 80 == 0:
            with torch.no_grad():
                p, _ = arm.vertices(ids, v)
                dd = field(p)
                col = np.unique(
                    np.r_[
                        list(columns),
                        dd.topk(8, dim=1, largest=False).indices.unique().cpu().numpy(),
                    ]
                )
                cf = arm.coeff[:, col].contiguous()
                ixs = [np.searchsorted(col, x) for x in selpoints]
        p, g = arm.vertices(ids, v, cf)
        rr = make(v)
        wr = g[:, world_i, :3, :3]
        loss = (
            0.016 * (v - start).square().mean()
            + 0.90 * torch.diff(v, n=2, dim=0).square().mean()
        )
        for j, (cc, tar) in enumerate(zip(ixs, goals)):
            err = (p[ids[:, None], cc] - tar).norm(dim=2)
            loss += (4800 if j < 2 else 1450) * (
                relu(err - 0.0006).square().mean(1) * weight
            ).mean() + 400 * relu(err * weight[:, None] - 0.0028).square().amax()
        violation = relu(-0.0010 - field(p))
        loss += (
            4000 * violation.amax(1).square().mean() + 2000 * violation.square().amax()
        )
        for lag, colid, cap in [(1, 1, 6.65), (15, 2, 69.0)]:
            a = (rr[lag:] - rr[:-lag]).square().sum((-1, -2)).clamp_min(1e-12).sqrt()
            loss += (
                15
                * relu(a - 2 * 2**0.5 * torch.sin(caps[:, colid] * 0.485))
                .square()
                .amax()
            )
            gstep = (wr[lag:] - wr[:-lag]).square().sum((1, 2)).clamp_min(1e-12).sqrt()
            loss += 23 * relu(gstep - 2 * 2**0.5 * np.sin(cap * D / 2)).square().amax()
        opt.zero_grad()
        loss.backward()
        opt.step()
    d["local"][:, arm.js, :3, :3] = (
        make(torch.cat([start[:, :6], q[:, 6:].clamp(lo, hi)], 1))
        .detach()
        .cpu()
        .numpy()
    )
    t = np.load(run / "a1-recorded-camera/tasks" / k / "extrinsics.npz")["timestamp_s"]
    sc, _ = measure(rig, d["local"], t)
    ax = evaluate(rig, d["local"])
    restore(
        rig,
        d["local"],
        "R",
        {i for i, v in enumerate(sc) if (v > rig.cap[i] + 0.05).any()}
        | {rig.idx(j) for j, v in ax.items() if v["max_excess_deg"] > 0.09},
    )
    np.savez_compressed(out / "worker.npz", **d)
    ck = inspect(rig, run, k, d, rig.fk(src["local"], src["world_transform"]), t, m)
    ck.update(
        method="opposed patches on registered upright watering handle",
        source_sha256=m["worker_sha256"],
        sha256=hashlib.sha256((out / "worker.npz").read_bytes()).hexdigest(),
    )
    write(out / "check.json", ck)
    run_check(run, root / "wrap", k)
    import shutil

    shutil.copyfile(dr / "targets.npz", out / "targets.npz")


if __name__ == "__main__":
    r = Path(sys.argv[1])
    sys.path.insert(0, str(r / "a1-hoi-quality"))
    solve(r)
