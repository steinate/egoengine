"""Collision-constraint generation on all native skin vertices, with contact retention."""

from solve_hoi import *
from validate import validate
import sys


def polish(key, version="final"):
    src = HERE / (key + "-" + version)
    out = HERE / (
        key + "-" + ("polished" if version == "final" else version + "-polished")
    )
    out.mkdir(exist_ok=True)
    data = dict(np.load(src / "worker.npz"))
    parts, table, _ = geometry(key)
    info = json.load(open(src / "retarget.json"))
    coll = []
    for n, (tri, m) in parts.items():
        a, b, c = field(tri, HERE / key / (n + "-solid-sdf.npz"))
        coll.append((tensor(a)[None, None], tensor(b), tensor(c), tensor(m)))
    for side in ("L", "R"):
        h = Hand(Human(), side, data["local"], data["world_transform"], dense=True)
        T = len(h.local)
        K = (T + 1) // 2 + 1
        rig = h.local
        full = (h.ids, h.offset, h.weights)

        def depths(p, a, b):
            return torch.stack(
                [sdf(p, (s, l, u, m[a:b])) for s, l, u, m in coll]
                + [p[:, :, 2] - table]
            ).amin(0)

        def subset(indices):
            h.ids, h.offset, h.weights = [v[indices] for v in full]

        with torch.no_grad():
            tip = h.tips
            subset(tip)
            original = h.vertices(rig)
        rng = np.random.default_rng(5)
        flex = torch.zeros((K, 19, 3), device="cuda", requires_grad=True)
        opt = torch.optim.Adam([flex], lr=0.014)
        joints = h.arm + h.digits
        scale = tensor(
            [
                [0.15, 0.12, 0.15],
                [0.30, 0.30, 0.30],
                [0.30, 0.015, 0.015],
                [0.3, 0.30, 0.30],
            ]
            + [[0.12, 0.06, 0.32]] * 15
        )

        def pose():
            q = F.interpolate(
                flex.flatten(1).T[None], size=T, mode="linear", align_corners=True
            )[0].T.reshape(T, 19, 3)
            loc = rig.clone()
            loc[:, joints, :3, :3] = rig[:, joints, :3, :3] @ rotation(q.tanh() * scale)
            return loc, q

        for round_i in range(5 if version in ("wrist", "load") else 3):
            loc, _ = pose()
            chosen = set(tip.tolist())
            chosen.update(rng.choice(len(full[0]), 100, replace=False).tolist())
            worst = 0
            with torch.no_grad():
                h.ids, h.offset, h.weights = full
                for a in range(0, T, 20):
                    b = min(T, a + 20)
                    d = depths(h.vertices(loc[a:b]), a, b)
                    worst = max(worst, -float(d.min()))
                    vals, idx = d.topk(6, largest=False, dim=1)
                    chosen.update(idx[vals < 0.004].cpu().tolist())
            if worst <= 0.0038:
                break
            ids = list(tip) + sorted(chosen - set(tip.tolist()))
            subset(ids)
            for it in range(75):
                loc, q = pose()
                p = h.vertices(loc)
                dist = depths(p, 0, T)
                clear = (F.relu(0.0035 - dist) * 100).square()
                keep = ((p[:, :5] - original) * 100).square().sum(-1)
                # Frame-tail term prevents a brief collision being diluted by a long clip.
                frame = clear.amax(1)
                loss = (
                    (22 if version in ("wrist", "load") else 10)
                    * (frame.mean() + frame.topk(max(1, T // 12)).values.mean())
                    + 2.5 * keep.mean()
                    + 0.8 * keep.amax(1).mean()
                    + 2 * q.square().mean()
                    + 6 * (q[1:] - q[:-1]).square().mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        data["local"] = pose()[0].detach().cpu().numpy()
    np.savez_compressed(out / "worker.npz", **data)
    (out / "retarget.json").write_text(json.dumps(info, indent=2))
    validate(key, out.name)


if __name__ == "__main__":
    polish(*sys.argv[1:])
