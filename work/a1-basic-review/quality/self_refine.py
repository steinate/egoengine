"""Separate colliding forearms, preferring the hand which is free during that interaction."""

from self_contact import *
from stabilize import smoothed
from contacts import verify
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
import torch.nn.functional as F
import os


def correct(h, key):
    dr = HERE / key
    before = read(dr / "self_collision-verdict.json")
    if before["passed"]:
        return
    src = dr / "worker.npz"
    data = dict(np.load(src))
    fit = read(LAYOUT / key / "fit.json")
    n = len(data["local"])
    report = read(dr / "contacts.json")
    bt = read(dr / "candidate-audit.json")
    a = {}
    vs = {}
    meshes = {}
    active = {}
    for s in "LR":
        a[s] = ArmSkin(h, s, data["local"], data["world_transform"], True)
        faces, core = hand_topology(a[s])
        ix, rf = np.unique(faces, return_inverse=True)
        faces = rf.reshape(-1, 3)
        edges = np.unique(
            np.sort(
                np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]]),
                axis=1,
            ),
            axis=0,
        )
        vs[s] = np.concatenate(
            [
                a[s]
                .vertices(slice(i, i + 24), coef=a[s].coeff[:, ix].contiguous())[0]
                .cpu()
                .numpy()
                for i in range(0, n, 24)
            ]
        )
        meshes[s] = faces, edges
        active[s] = np.zeros(n, bool)
        for x in events(fit, s):
            b, e = interval(x)
            active[s][b:e] = True
    cortex = mesh_scene(core)
    lo, hi = core.min((0, 1)), core.max((0, 1))
    corrections = {s: np.zeros((n, 3)) for s in "LR"}
    for i in range(n):
        hands = []
        for s in "LR":
            faces, edges = meshes[s]
            v = vs[s][i]
            p, q = v[edges[:, 0]], v[edges[:, 1]]
            hands.append((p, q, v[faces], v.min(0), v.max(0)))
            depth = intersect(p, q, cortex, lo, hi)
            if depth > 0.0008:
                # Front of an upright torso points toward the table.
                fwd = np.cross([0.0, 0.0, 1.0], fit["right"])
                corrections[s][i] += (0.012 + 2.8 * depth) * fwd
        if (
            np.minimum(hands[0][4], hands[1][4]) >= np.maximum(hands[0][3], hands[1][3])
        ).all():
            depth = 0.0
            for j, other in [(0, 1), (1, 0)]:
                p, q = hands[j][:2]
                _, _, tri, lower, upper = hands[other]
                depth = max(depth, intersect(p, q, mesh_scene(tri), lower, upper))
            if depth > 0.0008:
                # Raise whichever hand can yield; if both carry, move in opposite lateral directions.
                for si, s in enumerate("LR"):
                    other = "R" if s == "L" else "L"
                    share = (
                        (0.15 if active[s][i] else 0.85)
                        if active[s][i] != active[other][i]
                        else 0.5
                    )
                    corrections[s][i] += (
                        share
                        * (0.018 + 4 * depth)
                        * (
                            a[s].sign * np.array(fit["right"])
                            + np.array([0, 0, 1 if si else 0.15])
                        )
                    )
    for s in "LR":
        model = a[s]
        q0 = project_params(model.params())
        d = corrections[s].copy()
        for j in range(3):
            d[:, j] = gaussian_filter1d(
                maximum_filter1d(np.maximum(d[:, j], 0), 9)
                - maximum_filter1d(np.maximum(-d[:, j], 0), 9),
                3,
            )
        ix = np.flatnonzero(np.linalg.norm(d, axis=1) > 0.0002)
        if not len(ix):
            continue
        subset = model.coeff[:, :5].contiguous()
        oldv, oldg = model.vertices(ix, q0[ix], subset)
        sh = model.ids[model.js[1]]
        el = model.ids[model.js[2]]
        wi = model.ids[model.js[3]]
        dq = tensor(d[ix])
        q = q0[ix, :9].clone().requires_grad_(True)
        opt = torch.optim.Adam([q], lr=0.012)
        for it in range(115):
            pp = project_params(torch.cat([q, q0[ix, 9:]], 1))
            v, g = model.vertices(ix, pp, subset)
            loss = (
                12 * (g[:, el, :3, 3] - oldg[:, el, :3, 3] - dq).square().sum(1).mean()
                + 18
                * (g[:, wi, :3, 3] - oldg[:, wi, :3, 3] - dq).square().sum(1).mean()
            )
            loss += (
                0.020 * (g[:, wi, :3, :3] - oldg[:, wi, :3, :3]).square().mean()
                + 0.1 * torch.diff(pp[:, :9] - q0[ix, :9], dim=0).square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        q0[ix] = project_params(torch.cat([q.detach(), q0[ix, 9:]], 1))
        data["local"][:, model.js, :3, :3] = (
            model.rotations(tensor(smoothed(h, model, q0.cpu().numpy()))).cpu().numpy()
        )
    bak = dr / "pre-self.npz"
    if not bak.exists():
        os.link(src, bak)
    tmp = dr / "self.npz"
    np.savez_compressed(tmp, **data)
    tmp.replace(src)
    accepted = False
    try:
        run(h, key)
        after = read(dr / "self_collision-verdict.json")
        new = verify(h, key)
        at = audit(h, key, True)
        accepted = after["deep_frames"] < before["deep_frames"] and all(
            at[s]["worst_table_mm"] >= -2
            and at[s]["opening_clearance_mm"] >= 8
            and new[s]["max_joint_step_change_deg"] <= 4
            and new[s]["max_joint_step_deg"] <= 12
            for s in "LR"
        )
        for s in "LR":
            accepted &= all(
                v["min_mm"] >= min(-2, report[s]["objects"][k]["min_mm"]) - 0.15
                for k, v in new[s]["objects"].items()
            )
            accepted &= all(
                x["bilateral_patch_fraction"] >= y["bilateral_patch_fraction"] - 0.01
                for x, y in zip(new[s]["holds"], report[s]["holds"])
            )
        write(
            dr / "self-fit.json",
            dict(
                old_frames=before["deep_frames"],
                new_frames=after["deep_frames"],
                accepted=bool(accepted),
            ),
        )
    finally:
        if not accepted:
            os.link(bak, tmp)
            tmp.replace(src)
            write(dr / "self_collision-verdict.json", before)
            write(dr / "contacts.json", report)
            write(dr / "candidate-audit.json", bt)


if __name__ == "__main__":
    h = Human()
    for r in read(LAYOUT / "tasks.json"):
        try:
            correct(h, r["key"])
        except Exception:
            import traceback

            traceback.print_exc()
