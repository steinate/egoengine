"""Fit a load-bearing Worker wrap to another affordance, or realize a hand-only feedback correction."""

import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from fit import HERE, LAYOUT, read, write, events, interval, object_data
from quality import Human, ArmSkin, torch, project_params, tensor
from cup_search import curves, export_probe, ease
from fit_affordance import passive_scene
from affordance import choose_targets

CUP = "hang_the_cup_on_rack_left_arm"
BOTTLE = "pour_Baijiu_left_arm"


def fit_wrist(a, seed, W, F, influence):
    """Bounded IK with the actual reference arm and unmodified fingers outside the action."""
    ref = project_params(a.params())
    q = ref[:, :9].clone().requires_grad_(True)
    f = tensor(F)
    target = tensor(W)
    coeff = a.coeff[:, :1].contiguous()
    opt = torch.optim.Adam([q], lr=0.012)
    for it in range(440):
        if it in (260, 360):
            opt.param_groups[0]["lr"] *= 0.4
        p = project_params(torch.cat((q, f), 1))
        _, g = a.vertices(q=p, coef=coeff)
        w = g[:, a.ids[a.js[3]]]
        error = 80 * (w[:, :3, 3] - target[:, :3, 3]).square().sum(1) + 0.65 * (
            w[:, :3, :3] - target[:, :3, :3]
        ).square().sum((1, 2))
        dx = q - ref[:, :9]
        loss = (
            error.mean()
            + 0.0012 * dx.square().mean()
            + 0.09 * torch.diff(dx, dim=0).square().mean()
            + 0.22 * torch.diff(dx, n=2, dim=0).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            q.copy_(project_params(torch.cat((q, f), 1))[:, :9])
    params = project_params(torch.cat((q.detach(), f), 1))
    out = {**seed, "local": seed["local"].copy()}
    changed = np.flatnonzero(influence > 1e-6)
    rotations = a.rotations(params).cpu().numpy()
    for j, idx in enumerate(a.js):
        out["local"][changed, idx, :3, :3] = rotations[changed, j]
    return out


def run(variation, correction):
    h = Human()
    refdir = HERE / CUP / "actual-wrap-021"
    ref = dict(np.load(refdir / "worker.npz"))
    old = ArmSkin(h, "L", ref["local"], ref["world_transform"], True)
    pads, g = old.vertices(coef=old.coeff[:, :5])
    wrist = g[:, old.ids[old.js[3]]].cpu().numpy()
    params = old.params().cpu().numpy()
    rz = dict(np.load(refdir / "probe.npz"))
    i = int(rz["b"]) + 45
    Tc = rz["T"][i]
    obj = "liquors"
    intent = "pour_bottle"
    if correction:
        key = CUP
        obj = "oo3d_object1"
        intent = "hang_cup"
        seed = ref
        arm = old
        path = HERE / key / "affordance" / ("hang_cup-fk-" + correction.parent.name)
        v = dict(np.load(correction))
        W = wrist.copy()
        W[:, :3, :3] = v["rotation"] @ wrist[:, :3, :3]
        W[:, :3, 3] = (v["rotation"] @ wrist[:, :3, 3, None])[:, :, 0] + v[
            "translation"
        ]
        F = params[:, 9:]
        influence = np.linalg.norm(W - wrist, axis=(1, 2))
    else:
        key = BOTTLE
        seed = dict(np.load(HERE / key / "worker.npz"))
        arm = ArmSkin(h, "L", seed["local"], seed["world_transform"], True)
        path = HERE / key / "affordance" / ("pour_bottle-prior-" + str(variation))
    fit = read(LAYOUT / key / "fit.json")
    b, e = next(interval(ev) for ev in events(fit, "L") if ev["object"] == obj)
    tri = np.load(HERE / key / "objects" / obj / "tri.npz")["tri"]
    T = object_data(key)[obj][3].cpu().numpy()
    if not correction:
        oldpads = arm.vertices(coef=arm.coeff[:, :5])[0].cpu().numpy()
        local = (oldpads[b:e] - T[b:e, None, :3, 3]) @ T[b:e, :3, :3]
        target, _, info = choose_targets(
            tri, T[0, 2, :3], np.median(local, 0), intent, variation
        )
        # Use the band of the actual bottle whose diameter matches the source grip.
        from affordance import surface_samples

        surf, _ = surface_samples(tri)
        up = T[0, 2, :3]
        height = surf @ up
        bottom, top = np.quantile(height, [0.005, 0.995])
        source = (pads[i].cpu().numpy() - Tc[:3, 3]) @ Tc[:3, :3]
        template = np.linalg.inv(Tc) @ wrist[i]
        origin = np.median(
            surf[
                (height > bottom + 0.2 * (top - bottom))
                & (height < bottom + 0.58 * (top - bottom))
            ],
            axis=0,
        )
        # Source mug body axis passes 20 mm behind its object origin along local Z.
        center = np.array([0, 0.0, -0.020])
        source_up = Tc[2, :3]
        thumb = source[0] - center
        thumb -= source_up * (thumb @ source_up)
        thumb /= np.linalg.norm(thumb)
        dst = target[0] - origin
        dst -= up * (dst @ up)
        dst /= np.linalg.norm(dst)
        src_basis = np.column_stack((thumb, np.cross(source_up, thumb), source_up))
        dst_basis = np.column_stack((dst, np.cross(up, dst), up))
        rot = dst_basis @ src_basis.T
        rr = surf - origin
        rr -= np.outer(rr @ up, up)
        zs = np.linspace(
            bottom + 0.25 * (top - bottom), bottom + 0.61 * (top - bottom), 22
        )
        radius = [
            np.quantile(np.linalg.norm(rr[abs(height - z) < 0.005], axis=1), 0.85)
            for z in zs
        ]
        z = zs[np.argmin(abs(np.asarray(radius) - 0.0375))]
        shift = (
            origin
            + up * (z - origin @ up)
            - rot
            @ (
                center
                + source_up * (np.mean(source, axis=0) @ source_up - center @ source_up)
            )
        )
        H = template.copy()
        H[:3, :3] = rot @ template[:3, :3]
        H[:3, 3] = rot @ template[:3, 3] + shift
        W, F = curves(h, seed, T, b, e, H, params[i, 9:], "wrap")
        influence = ease((np.arange(len(T)) - b + 56) / 20) * ease(
            (e + 40 - np.arange(len(T))) / 20
        )
    result = fit_wrist(arm, seed, W, F, influence)
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / "worker.npz", **result)
    z = passive_scene(key, obj, fit, T, tri, b, e, intent)
    export_probe(z, h, result, None, path / "probe.npz")
    write(
        path / "fit.json",
        {
            "family": "body_wrap",
            "prior": str(refdir),
            "intent": intent,
            "variation": variation,
            "feedback": str(correction) if correction else None,
        },
    )
    print(path, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variation", type=int, default=0)
    p.add_argument("--correction", type=Path)
    a = p.parse_args()
    run(a.variation, a.correction)
