from extract_mesh import RUN, ROOT, REG, Rig, read, write, skin_points
from grip import fit
from arm_path import solve_arm
from joints import exp, logrot
from polish import restore
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from pathlib import Path
import numpy as np, sys, hashlib, shutil


def smooth(x):
    x = np.clip(x, 0, 1)
    return x**3 * (10 + x * (-15 + 6 * x))


def mix(src, dst, w):
    return exp(logrot(dst @ src.swapaxes(-1, -2)) * w[..., None]) @ src


def lowpass(a, sigma):
    return gaussian_filter1d(a, sigma, axis=0, mode="nearest")


def rotfilter(rot, sigma):
    u, _, v = np.linalg.svd(lowpass(rot, sigma))
    return u @ v


def solve(k):
    cfg = read(REG / k / "config.json")
    dr = ROOT / "final" / k
    dr.mkdir(parents=True, exist_ok=True)
    src = REG / k / "worker.npz"
    seed = ROOT / "seed" / k
    seed.mkdir(parents=True, exist_ok=True)
    if not (seed / "worker.npz").exists():
        shutil.copyfile(src, seed / "worker.npz")
        shutil.copyfile(REG / k / "config.json", seed / "config.json")
    src = seed / "worker.npz"
    cfg = read(seed / "config.json")
    d = dict(np.load(src))
    h = Rig(RUN)
    l = d["local"]
    n = len(l)
    fr = np.arange(n)
    g = h.fk(l, d["world_transform"])
    model = {p.stem: dict(np.load(p)) for p in (ROOT / "profiles" / k).glob("*.npz")}
    z = np.load(Path(cfg["source_scene"]).parent / "trajectory.npz")
    events = []
    for s, side in [("L", "left"), ("R", "right")]:
        # Command edges allow contact to end before a dropped item falls into a bin.
        closed = z["master_actions." + side + "_gripper.openness"].ravel() < 0.6
        starts = np.flatnonzero(np.diff(np.r_[False, closed, False].astype(int)) == 1)
        ends = np.flatnonzero(np.diff(np.r_[False, closed, False].astype(int)) == -1)
        w = g[:, h.idx(s + "_Hand")]
        wp = lowpass(w[:, :3, 3], 4)
        wr = rotfilter(w[:, :3, :3], 4)
        for b, e in zip(starts, ends):
            scores = {}
            for name, m in model.items():
                if side not in name:
                    continue
                pose = m["T"]
                C = pose[:, :3, :3] @ m["center"] + pose[:, :3, 3]
                scores[name] = float(np.max(np.linalg.norm(C[b:e] - C[b], axis=1)))
            name = max(scores, key=scores.get)
            assert scores[name] > 0.05
            m = model[name]
            T = m["T"]
            tag = dr / (name + "-anchor.npz")
            if tag.exists():
                a = np.load(tag)
                grip = a["grip"]
                ids = a["ids"].tolist()
                rot = a["rot"]
                rule = read(tag.with_suffix(".json"))
            else:
                grip, ids, rot, rule = fit(h, l, g, s, int(b), m)
                np.savez_compressed(tag, grip=grip, ids=ids, rot=rot)
                write(tag.with_suffix(".json"), rule)
            # Clamp the item transform outside support. Blend into/out of a pregrasp clear of the rim.
            tc = np.clip(fr, b, e - 1)
            target = T[tc] @ grip
            weight = smooth((fr - b + 53) / 45) * smooth((e + 42 - fr) / 38)
            gap = np.maximum(b - fr, fr - e + 1)
            target[:, :3, 3] += np.array([0, 0, 0.064]) * smooth(gap / 24)[:, None]
            wp = wp * (1 - weight[:, None]) + target[:, :3, 3] * weight[:, None]
            wr = mix(wr, target[:, :3, :3], weight)
            digit = smooth((fr - b + 23) / 23) * smooth((e + 18 - fr) / 18)
            old = rotfilter(l[:, ids, :3, :3], 4)
            l[:, ids, :3, :3] = mix(old, rot, digit[:, None])
            events.append(
                dict(
                    side=s,
                    object=name,
                    start=int(b),
                    end_exclusive=int(e),
                    asset=str(m["asset"]),
                    displacement_candidates_m=scores,
                    **rule
                )
            )
            print(k, s, b, e, name, rule["kind"], flush=True)
        solve_arm(h, l, g, s, lowpass(wp, 1.3), rotfilter(wr, 1.3))
        ids = {
            h.idx(s + "_" + j)
            for j in ["Clavicle", "Upperarm", "Forearm", "Hand"]
            + [
                f + str(i)
                for f in ["Thumb", "Index", "Mid", "Ring", "Pinky"]
                for i in (1, 2, 3)
            ]
        }
        restore(h, l, s, ids)
    worker = dr / "worker.npz"
    np.savez_compressed(worker, **d)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    write(
        dr / "recipe.json",
        dict(
            task=k,
            source_sha256=sha(src),
            motion_sha256=sha(worker),
            events=events,
            method="CAD-surface shape-specific opposition, object-frame transport through commanded release, temporally coupled bounded Worker IK",
        ),
    )
    for v, view in cfg["views"].items():
        dst = ROOT / "review" / v / k
        dst.mkdir(parents=True, exist_ok=True)
        m = dict(view["input"], worker=str(worker), worker_sha256=sha(worker))
        write(dst / "input.json", m)
        shutil.copyfile(
            REG / k / "views" / v / "extrinsics.npz", dst / "extrinsics.npz"
        )


if __name__ == "__main__":
    solve(sys.argv[1])
