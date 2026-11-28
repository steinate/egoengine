"""Park the inactive arm away from the recorded lens, preserving the operating arm."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch


def park(run, output):
    sys.path.insert(0, str(run / "a1-hoi-quality"))
    from quality import Human, ArmSkin, project_params, tensor, table_distance

    key = "watering_plants_left_arm"
    folder = run / "a1-recorded-camera/tasks" / key
    saved = run / "a1-recorded-camera/watering/source" / key
    if (saved / "input.json").is_file():
        folder = saved
    m = json.loads((folder / "input.json").read_text())
    raw = dict(np.load(m["worker"]))
    fit = json.loads((Path(m["layout"]) / "fit.json").read_text())
    # Refuse to park an arm that is actually used in the demonstration.
    from fit import events

    if events(fit, "R"):
        raise ValueError("The right hand has recorded contact.")
    h = Human()
    a = ArmSkin(h, "R", raw["local"], raw["world_transform"], True)
    cam = np.load(folder / "extrinsics.npz")["T_world_from_camera_cv"]
    selected = np.unique(
        np.r_[np.arange(0, len(cam), max(1, len(cam) // 24)), len(cam) - 1]
    )
    c = tensor(cam[selected])
    n = len(selected)
    ref = a.params()
    ids = torch.as_tensor(selected, device=c.device)
    q = ref[:1, :9].detach().clone().requires_grad_()
    fingers = ref[ids, 9:]
    rng = np.random.default_rng(731)
    cols = np.unique(
        np.r_[
            np.arange(5),
            rng.choice(a.count, 240, False),
            rng.choice(np.arange(a.count, len(a.dom)), 400, False),
        ]
    )
    cf = a.coeff[:, cols].contiguous()
    base = ref[0, :9].detach()
    opt = torch.optim.Adam([q], lr=0.028)
    for step in range(380):
        if step in (240, 330):
            opt.param_groups[0]["lr"] *= 0.42
        full = project_params(torch.cat([q.expand(n, -1), fingers], 1))
        v, g = a.vertices(ids, q=full, coef=cf)
        xyz = (v - c[:, None, :3, 3]) @ c[:, :3, :3]
        # Keep the near portion of the sleeve outside the recorded frustum.
        # More distant parts of the resting hand may enter from the edge.
        x, y, z = xyz.unbind(-1)
        outside = torch.stack([x.abs() - 1.03 * z, y.abs() - 0.60 * z, -z], -1).amax(-1)
        threat = torch.minimum(0.082 - outside, 0.22 - z).relu()
        elbow = g[:, a.ids[a.js[2]], :3, 3]
        wrist = g[:, a.ids[a.js[3]], :3, 3]
        shoulder = g[:, a.ids[a.js[1]], :3, 3]
        # Rest alongside the torso, away from the centreline and the work area.
        dst = shoulder + tensor([0.10, -0.07, -0.48])
        loss = 280 * threat.amax(1).square().mean() + 35 * threat.square().mean()
        loss += (
            6 * (wrist - dst).square().sum(1).mean()
            + 12 * (shoulder[:, 0] + 0.03 - elbow[:, 0]).relu().square().mean()
        )
        loss += (
            180 * (0.012 - table_distance(v, fit)).relu().amax(1).square().mean()
            + 0.018 * (q - base).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            q.copy_(project_params(torch.cat([q, ref[:1, 9:]], 1))[:, :9])
    data = {**raw, "local": raw["local"].copy()}
    full = project_params(torch.cat([q.detach().expand(len(ref), -1), ref[:, 9:]], 1))
    # Only the collarbone, upper arm, elbow and wrist are edited.
    data["local"][:, a.js[:4], :3, :3] = a.rotations(full)[:, :4].cpu().numpy()
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "worker.npz", **data)
    keep = np.ones(data["local"].shape[1], bool)
    keep[a.js[:4]] = False
    assert np.array_equal(data["local"][:, keep], raw["local"][:, keep])
    print(
        "parked", q.detach().cpu().numpy(), wrist[0].detach().cpu().numpy(), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    park(a.run, a.out)
