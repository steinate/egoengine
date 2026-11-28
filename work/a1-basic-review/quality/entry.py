"""Resolve opening interpenetration, retaining legitimate frame-zero source grasps."""

from stabilize import *
from contacts import verify


def run_entry(h, key):
    dr = HERE / key
    fit = read(LAYOUT / key / "fit.json")
    data = dict(np.load(dr / "worker.npz"))
    l = data["local"].copy()
    shapes = object_data(key)
    n = min(len(l), 56)
    idx = np.arange(n)
    fade = tensor(np.clip((n - 1 - idx) / 24, 0, 1))
    times = tensor(np.clip((n - 4 - idx) / 24, 0, 1))
    for side in "LR":
        active = {e["object"] for e in events(fit, side) if interval(e)[0] == 0}
        a = ArmSkin(h, side, l[:n], data["world_transform"], True)
        q0 = project_params(a.params())
        before = read(dr / "contacts.json")[side]["objects"]
        nearby = [
            k for k in shapes if before[k]["opening_mm"] < (-1.4 if k in active else 10)
        ]
        if not nearby:
            continue
        nearby = [k for k in shapes if before[k]["opening_mm"] < 180]
        q = q0.clone().requires_grad_(True)
        opt = torch.optim.Adam([q], lr=0.009)
        for it in range(160):
            if it in (100, 135):
                opt.param_groups[0]["lr"] *= 0.42
            param = project_params(q0 + (q - q0) * fade[:, None])
            v, g = a.vertices(q=param)
            d = table_distance(v, fit)
            loss = 200 * (F.relu(0.012 - d).amax(1).square() * times).mean()
            for k in nearby:
                field, lo, hi, T = shapes[k]
                ds = sdf(v, (field, lo, hi, T[:n]))
                margin = -0.00035 if k in active else 0.014
                gap = F.relu(margin - ds)
                loss += (
                    450 * ((gap.amax(1).square() + gap.square().mean(1)) * times).mean()
                )
                if k in active:
                    for bone in ("Thumb3", "Index3"):
                        ix = a.dom == h.idx(side + "_" + bone)
                        patch = ds[:, ix].abs().topk(5, largest=False).values.mean(1)
                        loss += 10 * (F.relu(patch - 0.0014).square() * times).mean()
            loss += (
                0.001 * (param - q0).square().mean()
                + 0.07 * torch.diff(param, dim=0).square().mean()
                + 0.25 * torch.diff(param, n=2, dim=0).square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        param = project_params(q0 + (q.detach() - q0) * fade[:, None])
        l[:n, a.js, :3, :3] = a.rotations(param).cpu().numpy()
    backup = dr / "pre-entry.npz"
    src = dr / "worker.npz"
    if not backup.exists():
        os.link(src, backup)
    data["local"] = l
    tmp = dr / "entry.npz"
    np.savez_compressed(tmp, **data)
    tmp.replace(src)
    audit(h, key, True)
    verify(h, key)
    print(key, flush=True)


if __name__ == "__main__":
    h = Human()
    for k in sys.argv[1:]:
        run_entry(h, k)
