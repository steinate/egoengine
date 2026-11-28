"""Tighten the worst remaining contact errors under finite-difference wrist bounds."""

from pathlib import Path
import sys, hashlib
import numpy as np
import torch
from torch.nn.functional import relu
from joints import Rig, read, write
from replan import euler, D
from refine import inspect
from verify import run_check
from remedy_batch import promote


def tighten(run, root, key, total, shoulder=False, special=False):
    from quality import ArmSkin, Human, tensor
    from solve_hoi import rotation
    from contact import phases, skin_points
    from joint_axes import evaluate
    from replan import temporal, exp, axis
    from surface_goal import connect

    h = Human()
    rig = Rig(run)
    m = read(run / "a1-recorded-camera/tasks" / key / "input.json")
    dr = root / "final" / key
    source = dict(np.load(m["worker"]))
    world = source["world_transform"]
    n = len(source["local"])
    t = np.load(run / "a1-recorded-camera/tasks" / key / "extrinsics.npz")[
        "timestamp_s"
    ]
    sf = key == "sort_the_table_waste"
    seed = root / ("surface" if sf else "remedy") / "final" / key
    if shoulder:
        seed = dr
        if (
            read(dr / "verify.json")["reasons"]
            and (root / "remedy/final" / key / "verify.json").exists()
        ):
            seed = root / "remedy/final" / key
    if special:
        seed = root / "precision/final" / key if sf else dr
    d = dict(np.load(seed / "worker.npz"))
    ref = rig.fk(source["local"], world)
    data = {}
    for side in "LR":
        ma = phases(m, side, n)
        if special:
            if not ma.any():
                continue
        elif shoulder:
            from shoulder import humeral

            if abs(humeral(rig, d["local"], side)).max() <= 89.9:
                continue
        elif not ma.any():
            continue
        arm = ArmSkin(h, side, d["local"], world, True)
        reference = ArmSkin(h, side, source["local"], world, True)
        rr = arm.rest[2].cpu().numpy().T @ d["local"][:, arm.js[2], :3, :3]
        elm = euler(rr, "XYZ")
        q = arm.params().cpu().numpy()
        q[:, 5] = elm[:, 0]
        q0 = tensor(np.c_[q, elm[:, 1]])
        v = q0.clone().requires_grad_()
        lo = tensor(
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
        hi = tensor(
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
        axis_np = rig.rest[rig.idx(side + "_Forearm"), :3, 3]
        bone_axis = tensor(axis_np / np.linalg.norm(axis_np))

        def bound(z):
            z = torch.clamp(z, lo, hi)
            cl, sh = z[:, :2], z[:, 2:5]
            sh = sh / (sh.norm(dim=1, keepdim=True) / (154.9 * D)).clamp_min(1)
            if shoulder:
                from humeral_bound import project_shoulder

                sh = project_shoulder(sh, bone_axis, 89.6 * D)
            return torch.cat(
                (
                    cl / (cl.norm(dim=1, keepdim=True) / (42.9 * D)).clamp_min(1),
                    sh,
                    z[:, 5:],
                ),
                1,
            )

        base_rot = arm.rotations

        def rots(x):
            R = base_rot(x[:, :26])
            roll = torch.zeros_like(x[:, :3])
            roll[:, 1] = x[:, 26]
            out = R.clone()
            out[:, 2] = R[:, 2] @ rotation(roll)
            return out

        arm.rotations = rots
        wi = arm.ids[arm.js[3]]
        inds = np.arange(n)
        orig, _ = reference.vertices(coef=reference.coeff[:, :5])
        goal = orig
        mask = tensor(ma)
        cols = np.arange(5)
        anchors = None
        if (
            sf
            and not shoulder
            or special
            and key in ("fold_short_shirts", "stack_the_boxes_left_right")
        ):
            ii, vi, xyz = connect(run, m, side, arm, inds, d["source_frame"])
            if len(ii):
                cols = np.unique(np.r_[cols, vi])
                anchors = (ii, np.searchsorted(cols, vi), tensor(xyz))
        sight = None
        if special and key in (
            "open_the_microwave_from_scratch",
            "close_the_microwave_right_arm",
        ):
            from sightline import LineOfSight

            sight = LineOfSight(run, key, arm, reference)
        can = None
        if special and sf and side == "R":
            from can_loss import CanGrip

            can = CanGrip(arm, m)
            cols = can.cols
        glass = None
        if special and key.startswith("pour_redwine"):
            from glass_loss import Glass

            glass = Glass(arm, reference, key)
        coeff = arm.coeff[:, cols].contiguous()
        caps = tensor(rig.cap[arm.js] * D)
        if shoulder and not ma.any():
            R = rots(bound(v)).detach().cpu().numpy()
            d["local"][:, arm.js, :3, :3] = R
            continue
        ref_w, ref_global = reference.vertices(coef=reference.coeff[:, :5])
        ref_wrist = ref_global[:, wi]
        opt = torch.optim.Adam([v], lr=0.009 if shoulder else 0.0035)
        best = None
        for it in range(total):
            if it in (total // 2, total * 3 // 4, total * 9 // 10):
                opt.param_groups[0]["lr"] *= 0.43
            x = bound(v)
            if glass and it % 100 == 0:
                glass.bind(arm, x.detach())
                coeff = glass.cf
            p, g = arm.vertices(inds, x, coeff)
            err = (p[:, :5] - goal).norm(dim=2) * mask
            held = err[mask.bool()]
            ex = relu(held - 0.006)
            pk = relu(held - 0.020)
            loss = (
                (1700 if not sf else 80) * ex.square().mean()
                + (1100 if not sf else 10) * pk.square().amax()
                + 0.014 * (x - q0).square().mean()
            )
            if shoulder:
                loss += (
                    1200 * ((p[:, :5] - goal).square().sum(2) * mask).mean()
                    + 220 * ((p[:, :5] - goal).square().sum(2)).mean()
                )
                loss += (
                    0.22 * (g[:, wi, :3, :3] - ref_wrist[:, :3, :3]).square().mean()
                    + 7 * (g[:, wi, :3, 3] - ref_wrist[:, :3, 3]).square().mean()
                )
                # Guard shape and orientation during the registered glass-neck hold.
                if key.startswith("pour_redwine_"):
                    loss += (
                        0.9
                        * (
                            (g[:, wi, :3, :3] - ref_wrist[:, :3, :3])
                            .square()
                            .sum((1, 2))
                            * mask.max(1).values
                        ).mean()
                    )
            if sight:
                loss += sight.loss(g, mask)
            if glass:
                loss += glass.loss(p, mask)
            if can:
                loss += can.loss(p)
            if anchors is not None:
                ai, aj, tar = anchors
                dist = (p[ai, aj] - tar).norm(dim=1)
                loss += (
                    16000 * relu(dist - 0.0015).square().mean()
                    + 1800 * relu(dist - 0.004).square().amax()
                )
            R = rots(x)
            W = g[:, wi, :3, :3]
            for lag, cap, wcap in [(1, caps[:, 1], 6.8), (15, caps[:, 2], 70)]:
                inc = (
                    (R[lag:] - R[:-lag]).square().sum((-1, -2)).clamp_min(1e-12).sqrt()
                )
                excess = relu(inc - 2 * 2**0.5 * torch.sin(cap * 0.485))
                loss += 35 * excess.square().amax() + 14 * excess.square().mean()
                inc = (W[lag:] - W[:-lag]).square().sum((1, 2)).clamp_min(1e-12).sqrt()
                exc = relu(inc - 2 * 2**0.5 * np.sin(wcap * D * 0.5))
                loss += 28 * exc.square().amax() + 7 * exc.square().mean()
            loss += (
                1.4 * torch.diff(x, n=2, dim=0).square().mean()
                + 0.07 * torch.diff(x, dim=0).square().mean()
            )
            val = float(loss.detach())
            if best is None or val < best[0]:
                best = (val, x.detach().clone())
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                v.copy_(bound(v))
        R = rots(best[1]).detach().cpu().numpy()
        d["local"][:, arm.js, :3, :3] = R
    phase = "special" if special else "upperarm" if shoulder else "precision"
    dest = root / phase / "final" / key
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "worker.npz", **d)
    ck = inspect(rig, run, key, d, ref, t, m)
    ck.update(
        method="framewise contact correction with world and local rotation bounds",
        source_sha256=m["worker_sha256"],
        sha256=hashlib.sha256((dest / "worker.npz").read_bytes()).hexdigest(),
    )
    write(dest / "check.json", ck)
    run_check(run, root / phase, key)
    qa = read(dest / "verify.json")
    print(key, ck["limits_ok"], qa["contact_peak_mm"], qa["reasons"], flush=True)
    if shoulder:
        from shoulder import humeral

        if max(abs(humeral(rig, d["local"], s)).max() for s in "LR") > 90.02:
            qa["reasons"].append("humeral twist")
        if key.startswith("pour_redwine_"):
            from check_vessel import check

            write(dest / "source.json", m)
            check(h, key, dest.parent)
            cc = read(dest / "skin-check.json")["after"]
            if cc["peak_inside_mm"] > 3 or cc["opposed_fraction"] < 0.97:
                qa["reasons"].append("exterior neck contact")
        write(dest / "verify.json", qa)
    if not qa["reasons"] and not (
        special
        and key in ("open_the_microwave_from_scratch", "close_the_microwave_right_arm")
    ):
        promote(dest, dr)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    root = run / "a1-joint-replan"
    sys.path.insert(0, str(run / "a1-hoi-quality"))
    for k in [a for a in sys.argv[2:] if not a.startswith("--")]:
        tighten(
            run,
            root,
            k,
            (
                850
                if "--special" in sys.argv
                else 750 if "--shoulder" in sys.argv else 650
            ),
            "--shoulder" in sys.argv or "--special" in sys.argv,
            "--special" in sys.argv,
        )
