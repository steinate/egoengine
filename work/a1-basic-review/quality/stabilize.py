"""Correct dense-skin table collision and motion discontinuities using each frame's active constraints."""

from fit import *
from scipy.ndimage import gaussian_filter1d
import os


def dense_vertices(a, q, fit):
    # Recompute collision witnesses after each pass to catch newly exposed skin vertices.
    sel = []
    values = []
    for i in range(0, len(q), 40):
        v, _ = a.vertices(slice(i, i + 40), q[i : i + 40])
        d = table_distance(v, fit)
        vals, idx = d.topk(3, largest=False)
        sel.extend(idx.reshape(-1).tolist())
        values.extend(vals[:, 0].tolist())
    u, c = np.unique(sel, return_counts=True)
    return u[np.argsort(c)[-190:]], np.array(values)


def smoothed(h, a, q):
    out = q.copy()
    # A symmetric filter on the bounded parameters has no frame delay. Only blend around actual jumps.
    for _ in range(12):
        R = a.rotations(tensor(out)).cpu().numpy()
        rv = (
            Rotation.from_matrix(
                (R[:-1].transpose(0, 1, 3, 2) @ R[1:]).reshape(-1, 3, 3)
            )
            .as_rotvec()
            .reshape(len(R) - 1, -1, 3)
        )
        vel = np.linalg.norm(rv, axis=-1).max(1) * 180 / np.pi
        acc = np.linalg.norm(np.diff(rv, axis=0), axis=-1).max(1) * 180 / np.pi
        bad = np.flatnonzero((np.r_[0, vel] > 8) | (np.r_[0, 0, acc] > 3.5))
        if not len(bad):
            break
        dist = np.abs(np.arange(len(out))[:, None] - bad).min(1)
        fac = np.exp(-0.5 * (dist / 4) ** 2)
        out += fac[:, None] * (
            gaussian_filter1d(out, 2.4, axis=0, mode="nearest") - out
        )
    return out


def run(h, key):
    dr = HERE / key
    fit = read(LAYOUT / key / "fit.json")
    base = dr / "fit-v1.npz"
    if not base.exists():
        os.link(dr / "worker.npz", base)
    data = dict(np.load(base))
    local = data["local"].copy()
    n = len(local)
    for side in "LR":
        a = ArmSkin(h, side, local, data["world_transform"], True)
        initial = project_params(a.params())
        q = tensor(smoothed(h, a, initial.cpu().numpy()))
        w = events(fit, side)
        mg = np.full(n, 0.0045)
        mg[:9] = 0.012
        margin = tensor(mg)
        qref = q.clone()
        for cycle in range(5):
            with torch.no_grad():
                witness, d = dense_vertices(a, q, fit)
            if np.all(d >= mg - 0.0015):
                break
            ix = torch.where(
                tensor(gaussian_filter1d(np.minimum(d - mg, 0), 4) < -1e-6).bool()
                | (tensor(d) < margin)
            )[0]
            # Preserve the timing of all rows outside the local correction window.
            if not len(ix):
                break
            coef = a.coeff[:, np.unique(np.r_[np.arange(5), witness])].contiguous()
            _, g0 = a.vertices(ix, q[ix], coef)
            wrist = a.ids[a.js[3]]
            goal = g0[:, wrist].detach()
            qvar = q[ix, :9].clone().requires_grad_(True)
            opt = torch.optim.Adam([qvar], lr=0.009)
            for it in range(50):
                params = project_params(torch.cat([qvar, q[ix, 9:]], 1))
                v, g = a.vertices(ix, params, coef)
                err = F.relu(margin[ix, None] - table_distance(v, fit))
                loss = 900 * err.amax(1).square().mean() + 5 * err.square().mean()
                loss += (
                    0.6 * (g[:, wrist, :3, 3] - goal[:, :3, 3]).square().sum(1).mean()
                )
                loss += (
                    0.001
                    * (g[:, wrist, :3, :3] - goal[:, :3, :3])
                    .square()
                    .sum((1, 2))
                    .mean()
                )
                full = q.clone()
                full[ix] = params
                change = full - qref
                loss += (
                    0.035 * torch.diff(change, dim=0).square().mean()
                    + 0.05 * torch.diff(change, n=2, dim=0).square().mean()
                    + 0.001 * change.square().mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
            q[ix] = project_params(torch.cat([qvar.detach(), q[ix, 9:]], 1))
            q = tensor(smoothed(h, a, q.cpu().numpy()))
        local[:, a.js, :3, :3] = a.rotations(q).cpu().numpy()
    data["local"] = local
    tmp = dr / "worker-next.npz"
    np.savez_compressed(tmp, **data)
    tmp.replace(dr / "worker.npz")
    audit(h, key, True)
    print("stable", key, flush=True)


if __name__ == "__main__":
    h = Human()
    for k in sys.argv[1:] or [r["key"] for r in read(LAYOUT / "tasks.json")]:
        try:
            run(h, k)
        except Exception:
            import traceback

            traceback.print_exc()
