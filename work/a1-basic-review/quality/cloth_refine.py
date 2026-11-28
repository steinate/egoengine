"""Iterate from true cloth/skin intersections, retaining each grasped material landmark."""

from cloth_sweep import *
from stabilize import smoothed
from cup_search import ease
import os, torch.nn.functional as F


def samples(a, frames, mesh, faces):
    edges = hand_edges(a)
    nmax = 18
    indices = np.zeros((len(frames), nmax), int)
    p = np.zeros((len(frames), nmax, 3))
    norm = np.zeros_like(p)
    w = np.zeros((len(frames), nmax))
    with torch.no_grad():
        for off in range(0, len(frames), 20):
            rows = frames[off : off + 20]
            xyz = a.vertices(rows)[0].cpu().numpy()
            for ii, (i, body) in enumerate(zip(rows, xyz)):
                v = mesh[i]
                lo, hi = v.min(0) - 0.004, v.max(0) + 0.004
                v0, v1 = body[edges[:, 0]], body[edges[:, 1]]
                mask = ((np.maximum(v0, v1) > lo) & (np.minimum(v0, v1) < hi)).all(1)
                if not mask.any():
                    continue
                sub = edges[mask]
                v0, v1 = v0[mask], v1[mask]
                delta = v1 - v0
                scene = mesh_scene(v[faces])
                hit = scene.cast_rays(
                    o3d.core.Tensor(np.ascontiguousarray(np.c_[v0, delta], dtype="f4")),
                    nthreads=2,
                )
                t = hit["t_hit"].numpy()
                normal = hit["primitive_normals"].numpy()
                keep = (t > 0) & (t < 1)
                if not keep.any():
                    continue
                delta = delta[keep]
                ed = sub[keep]
                inter = v0[keep] + delta * t[keep, None]
                normal = normal[keep]
                width = np.minimum(t[keep], 1 - t[keep]) * abs((normal * delta).sum(1))
                chosen = np.argsort(-width)
                added = set()
                for j in chosen:
                    if width[j] < 0.0006 or len(added) >= nmax:
                        break
                    j0, j1 = ed[j]
                    # Choose the side on which this digit's centre lies and clear its opposite endpoint.
                    group = a.dom == a.dom[j0]
                    center = body[group].mean(0)
                    nn = normal[j] * np.sign((center - inter[j]) @ normal[j])
                    who = j0 if (body[j0] - body[j1]) @ nn < 0 else j1
                    if who in added:
                        continue
                    slot = len(added)
                    added.add(who)
                    row = off + ii
                    indices[row, slot] = who
                    p[row, slot] = inter[j]
                    norm[row, slot] = nn
                    w[row, slot] = 1
    return indices, tensor(p), tensor(norm), tensor(w)


def repair(h, key):
    dr = HERE / key
    old = read(dr / "cloth-crossing.json")
    fit = read(LAYOUT / key / "fit.json")
    src = dr / "worker.npz"
    orig = dict(np.load(src))
    data = dict(orig)
    data["local"] = orig["local"].copy()
    n = len(data["local"])
    st = Usd.Stage.Open(fit["source"])
    m = UsdGeom.Mesh(st.GetPrimAtPath("/root/model/triangles"))
    mesh = np.array([np.asarray(m.GetPointsAttr().Get(i + 1)) for i in range(n)])
    faces = np.asarray(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    frames = np.unique(np.r_[np.arange(0, n, 3), n - 1])
    ii = torch.tensor(frames, device="cuda")
    for side in "LR":
        for cycle in range(2):
            a = ArmSkin(h, side, data["local"], data["world_transform"], True)
            indices, p, normal, weight = samples(a, frames, mesh, faces)
            if not weight.any():
                break
            sel, remap = np.unique(
                np.r_[np.arange(5), indices.ravel()], return_inverse=True
            )
            index = remap[5:].reshape(indices.shape)
            cf = a.coeff[:, sel].contiguous()
            q0 = project_params(a.params())[ii]
            q = q0.clone().requires_grad_(True)
            initial, _ = a.vertices(ii, q=q0, coef=cf)
            opt = torch.optim.Adam([q], lr=0.011)
            active = np.zeros(len(ii))
            ev = events(fit, side)
            for x in ev:
                b, e = interval(x)
                active[(frames >= b) & (frames < e)] = 1
            for it in range(90):
                if it == 60:
                    opt.param_groups[0]["lr"] *= 0.35
                qp = project_params(q)
                v, _ = a.vertices(ii, qp, cf)
                at = v[np.arange(len(ii))[:, None], index]
                sd = ((at - p) * normal).sum(2)
                loss = (
                    340
                    * (F.relu(0.0018 - sd) * weight).square().sum()
                    / (weight.sum() + 1)
                )
                loss += (
                    75
                    * (
                        (v[:, :2] - initial[:, :2]).square().sum(2).mean(1)
                        * tensor(active)
                    ).mean()
                )
                loss += (
                    150 * F.relu(0.003 - table_distance(v, fit)).amax(1).square().mean()
                )
                loss += (
                    0.0008 * (qp - q0).square().mean()
                    + 0.012 * torch.diff(qp - q0, dim=0).square().mean()
                    + 0.065 * torch.diff(qp, n=2, dim=0).square().mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    q.copy_(project_params(q))
            val = q.detach().cpu().numpy()
            full = np.stack([np.interp(np.arange(n), frames, y) for y in val.T], 1)
            data["local"][:, a.js, :3, :3] = (
                a.rotations(tensor(smoothed(h, a, full))).cpu().numpy()
            )
    backup = dr / "pre-cloth.npz"
    if not backup.exists():
        os.link(src, backup)
    tmp = dr / "cloth-trial.npz"
    np.savez_compressed(tmp, **data)
    tmp.replace(src)
    from cloth_audit import run as contact_check

    oldhold = read(dr / "cloth-contact.json")
    oldt = read(dr / "candidate-audit.json")
    sweep(h, key)
    contact_check(h, key)
    r = audit(h, key, True)
    new = read(dr / "cloth-crossing.json")
    newhold = read(dr / "cloth-contact.json")

    def coverage(d):
        return min(x["opposed_material_fraction"] for s in "LR" for x in d[s]["holds"])

    accepted = (
        new["deep_crossing_frames"] < old["deep_crossing_frames"]
        and coverage(newhold) >= coverage(oldhold) - 0.002
        and min(d["worst_table_mm"] for d in r.values()) >= -0.002 * 1000
    )
    write(
        dr / "cloth-refinement.json",
        dict(
            before=old,
            after=new,
            old_contact=coverage(oldhold),
            new_contact=coverage(newhold),
            accepted=bool(accepted),
        ),
    )
    if not accepted:
        os.link(backup, tmp)
        tmp.replace(src)
        write(dr / "cloth-crossing.json", old)
        write(dr / "cloth-contact.json", oldhold)
        write(dr / "candidate-audit.json", oldt)


if __name__ == "__main__":
    h = Human()
    for k in sys.argv[1:]:
        repair(h, k)
