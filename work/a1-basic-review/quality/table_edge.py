"""Route the limb above the tabletop edge before moving it over the work surface."""

from stabilize import *
from scipy.ndimage import maximum_filter1d


def repair(h, key):
    dr = HERE / key
    fit = read(LAYOUT / key / "fit.json")
    src = dr / "worker.npz"
    data = dict(np.load(src))
    local = data["local"].copy()
    for side in "LR":
        r = read(dr / "candidate-audit.json")[side]
        if r["worst_table_mm"] >= -2:
            continue
        a = ArmSkin(h, side, local, data["world_transform"], True)
        q = project_params(a.params())
        c, edge = table_frame(fit)
        lens = edge.norm(dim=1)
        for roundno in range(8):
            worst, trace = dense_vertices(a, q, fit)
            if trace.min() > -0.0002:
                break
            ix = np.flatnonzero(maximum_filter1d((trace < 0.001).astype("i4"), 41))
            idx = torch.tensor(ix, device="cuda")
            goal = q.clone()
            cf = a.coeff[:, worst].contiguous()
            start = q[idx, :9].clone().requires_grad_()
            opt = torch.optim.Adam([start], lr=0.009)
            for it in range(95):
                cand = project_params(torch.cat([start, q[idx, 9:]], 1))
                v, _ = a.vertices(idx, cand, cf)
                uv = (v - c) @ (edge / lens[:, None]).T
                inside = ((uv > -0.045) & (uv < lens + 0.045)).all(-1)
                lift = F.relu(c[2] + 0.008 - v[:, :, 2]) * inside
                full = q.clone()
                full[idx] = cand
                loss = (
                    1200 * lift.amax(1).square().mean()
                    + 0.01 * (full - goal).square().mean()
                    + 0.7 * torch.diff(full, dim=0).square().mean()
                    + 2 * torch.diff(full, n=2, dim=0).square().mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            q[idx] = project_params(torch.cat([start.detach(), q[idx, 9:]], 1))
            q = tensor(smoothed(h, a, q.cpu().numpy()))
        local[:, a.js, :3, :3] = a.rotations(q).cpu().numpy()
    data["local"] = local
    bak = dr / "pre-edge.npz"
    if not bak.exists():
        os.link(src, bak)
    tmp = dr / "edge.npz"
    np.savez_compressed(tmp, **data)
    tmp.replace(src)
    print(key, audit(h, key, True), flush=True)


if __name__ == "__main__":
    h = Human()
    for k in sys.argv[1:]:
        repair(h, k)
