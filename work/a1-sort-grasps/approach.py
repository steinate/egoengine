"""Select a monotone final approach to an already-supported grip, checking the actual skin against the bottle."""

from extract_mesh import RUN, ROOT, Rig, read, write, skin_points
from grip import Surface
from joints import exp, logrot, geo
from scipy.ndimage import gaussian_filter1d
import hashlib, numpy as np, sys, shutil


def adjust(k):
    dr = ROOT / "final" / k
    f = dr / "worker.npz"
    bak = dr / "pre-approach.npz"
    if not bak.exists():
        shutil.copyfile(f, bak)
    d = dict(np.load(bak))
    r = read(dr / "recipe.json")
    e = next(e for e in r["events"] if e["object"] == "pick_object_right")
    b = e["start"]
    s = e["side"]
    h = Rig(RUN)
    m = np.load(ROOT / "profiles" / k / (e["object"] + ".npz"))
    surf = Surface(m["tri"])
    mesh = np.load(RUN / "a1-joint-replan" / ("skin-" + s + ".npz"))
    a = b - 65
    z = b + 4
    fr = np.arange(a, z)
    base = d["local"][a:z]
    inv = np.linalg.inv(m["T"][a:z])
    ids = [
        j
        for j, n in enumerate(h.names)
        if n.startswith(s + "_")
        and any(
            x in n
            for x in (
                "Upperarm",
                "Forearm",
                "Hand",
                "Clavicle",
                "Thumb",
                "Index",
                "Mid",
                "Ring",
                "Pinky",
            )
        )
    ]
    finger = np.array(
        [
            any(x in h.names[j] for x in ("Thumb", "Index", "Mid", "Ring", "Pinky"))
            for j in ids
        ]
    )
    # Score the actual fully-weighted skin, first on a fixed broad sample, then densely.
    keep = np.unique(np.r_[np.arange(5), np.arange(0, len(mesh["dom"]), 4)])

    def score(l, idx):
        g = h.fk(l, d["world_transform"])
        p = skin_points(RUN, s, g, idx)
        p = p @ inv[:, :3, :3].transpose(0, 2, 1) + inv[:, None, :3, 3]
        depth = np.maximum(0, -surf.sdf(p).min(1)) * 1000
        w = g[:, h.idx(s + "_Hand")]
        step = geo(w[1:, :3, :3] @ w[:-1, :3, :3].transpose(0, 2, 1)).max()
        acc = np.linalg.norm(np.diff(w[:, :3, 3], n=2, axis=0), axis=-1) * 1000
        rr = l[:, ids, :3, :3]
        joint = np.maximum(
            0, geo(rr[1:] @ rr[:-1].swapaxes(-1, -2)) - h.cap[ids, 1]
        ).max()
        span = np.maximum(
            0, geo(rr[15:] @ rr[:-15].swapaxes(-1, -2)) - h.cap[ids, 2]
        ).max()
        return depth[1 : b - a].max() + 12 * max(0, step - 6.4) + 18 * (
            joint + span
        ) + 0.05 * acc.max(), [
            float(depth[1 : b - a].max()),
            float(step),
            float(joint),
            float(span),
            float(acc.max()),
        ]

    def pose(span, lead, fspan, anchor):
        l = base.copy()
        src = l[:, ids, :3, :3].copy()
        goal = base[b - a, ids, :3, :3]
        if anchor:
            start = max(0, b - a - span)
            src[start : b - a] = base[start, ids, :3, :3]
        w = np.clip((fr - b + span) / (span - lead), 0, 1)
        fw = np.clip((fr - b + fspan) / fspan, 0, 1)
        ww = np.broadcast_to(w[:, None], (len(fr), len(ids))).copy()
        ww[:, finger] = fw[:, None]
        ww = ww**2 * (3 - 2 * ww)
        q = src @ exp(logrot(src.swapaxes(-1, -2) @ goal) * ww[:, :, None])
        l[: b - a, ids, :3, :3] = q[: b - a]
        return l

    options = []
    for span in (12, 20, 28, 40, 52):
        for lead in (0, 3, 6):
            for fspan in (12, 23):
                for anchor in (False, True):
                    pars = (span, lead, fspan, anchor)
                    options.append((score(pose(*pars), keep)[0], pars))
    finalists = []
    for _, pars in sorted(options)[:9]:
        l = pose(*pars)
        sc, q = score(l, slice(None))
        finalists.append((sc, pars, q))
    sc, params, metrics = min(finalists)
    original = score(base, slice(None))
    print(k, "prior", original, "chosen", params, metrics, flush=True)
    if sc < original[0]:
        d["local"][a:z] = pose(*params)
        r["pregrasp_refinement"] = dict(
            object=e["object"],
            span=params[0],
            arrive_early=params[1],
            finger_span=params[2],
            fixed_anchor=params[3],
            geometry=metrics,
        )
    np.savez_compressed(f, **d)
    r["motion_sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
    write(dr / "recipe.json", r)
    dest = ROOT / "review/tasks" / k / "input.json"
    meta = read(dest)
    meta.update(worker=str(f), worker_sha256=r["motion_sha256"])
    write(dest, meta)


if __name__ == "__main__":
    adjust(sys.argv[1])
