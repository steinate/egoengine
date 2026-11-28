"""Restore distal contact after collision repair using slack along the actual target surface."""

from solve_hoi import *
from validate import validate
from interaction import inspect
import sys


def settle(key, version):
    src = HERE / (key + "-" + version)
    out = HERE / (key + "-settled")
    out.mkdir(exist_ok=True)
    w = dict(np.load(src / "worker.npz"))
    parts, table, _ = geometry(key)
    ret = json.load(open(src / "retarget.json"))
    fields = {}
    bands = {}
    for n, (tri, m) in parts.items():
        f, l, u = field(tri, HERE / key / (n + "-solid-sdf.npz"))
        fields[n] = tensor(f)[None, None], tensor(l), tensor(u), tensor(m)
        bands[n] = 0.55 * np.linalg.norm((u - l) / (np.array(f.shape[::-1]) - 1))
    for side in set(c["side"][0].upper() for c in ret["contacts"]):
        h = Hand(Human(), side, w["local"], w["world_transform"], dense=True)
        T = len(h.local)
        base = h.local
        full = (h.ids, h.offset, h.weights)
        skin = load_skin(h.h, side, True)
        dom = skin["ids"][np.arange(len(skin["ids"])), skin["weight"].argmax(1)]
        orig = []
        for a in range(0, T, 24):
            orig.append(h.vertices(base[a : a + 24]).cpu())
        orig = torch.cat(orig).numpy()
        q = torch.zeros((1 + (T + 1) // 2, 19, 3), device="cuda", requires_grad=True)
        opt = torch.optim.Adam([q], lr=0.019)
        lim = tensor(
            [
                [0.15, 0.10, 0.15],
                [0.25, 0.25, 0.25],
                [0.21, 0.02, 0.02],
                [0.17, 0.17, 0.17],
            ]
            + [[0.15, 0.06, 0.44]] * 15
        )
        joints = h.arm + h.digits

        def pose():
            f = (
                F.interpolate(
                    q.flatten(1).T[None], size=T, mode="linear", align_corners=True
                )[0]
                .T.reshape(T, 19, 3)
                .tanh()
                * lim
            )
            p = base.clone()
            p[:, joints, :3, :3] = base[:, joints, :3, :3] @ rotation(f)
            return p

        targets = []
        essential = set(h.tips)
        for c in ret["contacts"]:
            if c["side"][0].upper() != side:
                continue
            gate = np.zeros(T)
            gate[c["start"] : c["end_exclusive"]] = 1
            ref = (c["start"] + c["end_exclusive"]) // 2
            for k in c["digits"]:
                ix = np.flatnonzero(
                    (dom == h.digits[3 * k + 2])
                    & (np.linalg.norm(orig[ref] - orig[ref, h.tips[k]], axis=1) < 0.011)
                )
                if len(ix) > 36:
                    ix = ix[np.linspace(0, len(ix) - 1, 36, dtype=int)]
                essential.update(ix)
                targets.append((c["link"], ix, tensor(gate), k))
        for nround in range(3):
            h.ids, h.offset, h.weights = full
            idx = set(essential)
            with torch.no_grad():
                loc = pose()
                for a in range(0, T, 24):
                    b = min(T, a + 24)
                    p = h.vertices(loc[a:b])
                    ds = [sdf(p, (s, l, u, m[a:b])) for s, l, u, m in fields.values()]
                    d = torch.stack(ds + [p[:, :, 2] - table]).amin(0)
                    val, ii = d.topk(8, largest=False, dim=1)
                    idx.update(ii[val < 0.004].cpu().tolist())
            ids = list(h.tips) + sorted(idx - set(h.tips))
            mp = {i: j for j, i in enumerate(ids)}
            h.ids, h.offset, h.weights = [z[ids] for z in full]
            op = [(n, [mp[j] for j in a], gate, k) for n, a, gate, k in targets]
            old = tensor(orig[:, h.tips])
            for i in range(85):
                p = h.vertices(pose())
                ds = {n: sdf(p, g) for n, g in fields.items()}
                signed = torch.stack([*ds.values(), p[:, :, 2] - table]).amin(0)
                e = F.relu(-0.0015 - signed) * 100
                bad = e.square().amax(1)
                loss = (
                    13 * bad.mean()
                    + 20 * bad.topk(max(1, T // 24)).values.mean()
                    + 0.28 * ((p[:, :5] - old) * 100).square().mean()
                    + 2 * (q[1:] - q[:-1]).square().mean()
                    + 0.35 * q.square().mean()
                )
                for n, ix, gate, k in op:
                    raw = ds[n][:, ix] + bands[n]
                    dist = F.relu(raw.abs() - 0.001).amin(1) * 100
                    loss += (
                        4 * (gate * dist.square()).sum() / gate.sum()
                        + 3 * (gate * dist.square()).topk(max(1, T // 22)).values.mean()
                    )
                opt.zero_grad()
                loss.backward()
                opt.step()
        w["local"] = pose().detach().cpu().numpy()
    np.savez_compressed(out / "worker.npz", **w)
    (out / "retarget.json").write_text(json.dumps(ret, indent=2))
    validate(key, out.name)
    inspect(key, out.name)


if __name__ == "__main__":
    settle(*sys.argv[1:])
