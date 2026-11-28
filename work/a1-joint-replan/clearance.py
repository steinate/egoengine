"""Correct isolated glass penetrations with smooth native angular offsets localized in time."""

from pathlib import Path
import sys, hashlib, numpy as np, torch
from torch.nn.functional import relu
from joints import Rig, read, write, measure
from replan import euler, D
from refine import inspect
from verify import run_check
from remedy_batch import promote
from shoulder import humeral
from joint_axes import evaluate


def clearance(run, dstroot, k):
    from quality import ArmSkin, Human, tensor, HERE
    from solve_hoi import rotation
    from vessel_geometry import Exterior
    from check_vessel import check

    root = run / "a1-joint-replan"
    src = (
        root / "clear/final" / k
        if (root / "clear/final" / k / "verify.json").exists()
        else root / "glass/final" / k
    )
    d = dict(np.load(src / "worker.npz"))
    h = Human()
    rig = Rig(run)
    m = read(run / "a1-recorded-camera/tasks" / k / "input.json")
    orig = dict(np.load(m["worker"]))
    ref = rig.fk(orig["local"], orig["world_transform"])
    t = np.load(run / "a1-recorded-camera/tasks" / k / "extrinsics.npz")["timestamp_s"]
    arm = ArmSkin(h, "R", d["local"], d["world_transform"], True)
    s = HERE / k / "objects/decanter"
    T = np.load(s / "field.npz")["T"]
    Tt = tensor(T)
    ext = Exterior(np.load(s / "tri.npz")["tri"], T[0, 2, :3])
    depth = []
    for ix in np.array_split(np.arange(len(t)), 36):
        verts, _ = arm.vertices(ix)
        dist = ext.distance((verts - Tt[ix, None, :3, 3]) @ Tt[ix, :3, :3])
        depth.extend(-dist.amin(1).cpu().numpy())
    peak = int(np.argmax(depth))
    ids = np.arange(max(0, peak - 13), min(len(t), peak + 14))
    wt = tensor(np.exp(-0.5 * ((ids - peak) / 3.7) ** 2))[:, None]
    # Preserve all proximal rotations and bind transforms exactly. Only distal drives and
    # the wrist may change by a few degrees in this short window.
    start = arm.params()[ids]
    old = arm.body[ids][:, arm.js, :3, :3].clone()
    off = tensor(np.zeros(22)).requires_grad_()
    opt = torch.optim.Adam([off], lr=0.006)
    cols = np.arange(len(arm.dom))
    cf = arm.coeff
    make = arm.rotations
    lo = tensor(
        np.r_[[-45, -21, -41], [-55, -69, -55, -3, -3], np.tile([-20, -4, -3], 4)] * D
    )
    hi = tensor(
        np.r_[[45, 21, 41], [55, 69, 82, 100, 82], np.tile([20, 94, 100], 4)] * D
    )
    # Apply bounded relative rotations even when the source uses independent DIP motion.
    rr0 = make(start)

    def mat(par):
        a = make(par)
        a = old @ rr0.transpose(-1, -2) @ a
        a[:, 1:3] = old[:, 1:3]
        return a

    arm.rotations = mat
    original_coords, _ = arm.vertices(ids)
    best = None
    for it in range(230):
        if it in (120, 185):
            opt.param_groups[0]["lr"] *= 0.43
        delta = wt * off.clamp(-0.13, 0.13)
        cl = (start[:, :2] + delta[:, :2].clamp(-0.04, 0.04)).clamp(
            tensor(np.array([-10, -24]) * D), tensor(np.array([38, 24]) * D)
        )
        v = torch.cat(
            [cl, start[:, 2:6], (start[:, 6:] + delta[:, 2:]).clamp(lo, hi)], 1
        )
        p, _ = arm.vertices(ids, v, cf)
        dist = ext.distance((p - Tt[ids, None, :3, 3]) @ Tt[ids, :3, :3])
        inside = relu(-0.00125 - dist)
        loss = (
            12000 * inside.square().amax()
            + 750 * inside.amax(1).square().mean()
            + 6 * (p - original_coords).square().sum(2).mean()
            + 0.0008 * off.square().sum()
        )
        val = float(loss.detach())
        if best is None or val < best[0]:
            best = val, mat(v).detach().cpu().numpy()
        opt.zero_grad()
        loss.backward()
        opt.step()
    d["local"][np.ix_(ids, arm.js, np.arange(3), np.arange(3))] = best[1]
    out = dstroot / "final" / k
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "worker.npz", **d)
    ck = inspect(rig, run, k, d, ref, t, m)
    ck.update(
        method="exterior neck grasp with localized clearance correction",
        source_sha256=m["worker_sha256"],
        sha256=hashlib.sha256((out / "worker.npz").read_bytes()).hexdigest(),
    )
    write(out / "check.json", ck)
    run_check(run, dstroot, k)
    qa = read(out / "verify.json")
    write(out / "source.json", m)
    check(h, k, out.parent)
    s = read(out / "skin-check.json")["after"]
    if s["peak_inside_mm"] > 3 or s["opposed_fraction"] < 0.97:
        qa["reasons"].append("exterior neck contact")
    if max(abs(humeral(rig, d["local"], side)).max() for side in "LR") > 90.02:
        qa["reasons"].append("humeral twist")
    if max(v["max_excess_deg"] for v in evaluate(rig, d["local"]).values()) > 0.10:
        qa["reasons"].append("native component limits")
    write(out / "verify.json", qa)
    if not qa["reasons"]:
        promote(out, root / "final" / k)
    print(peak, qa["reasons"], s, flush=True)


if __name__ == "__main__":
    r = Path(sys.argv[1])
    sys.path.insert(0, str(r / "a1-hoi-quality"))
    clearance(r, r / "a1-joint-replan/clear", "pour_redwine_right_arm")
