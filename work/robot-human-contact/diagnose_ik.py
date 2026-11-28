"""Independent bounded FK diagnostic for a saved contact frame; no file changes."""

import argparse, json
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares

p = argparse.ArgumentParser()
for name in ["contacts", "grasps", "motion"]:
    p.add_argument("--" + name, type=Path, required=True)
a = p.parse_args()
record = json.loads((a.contacts / "contacts.json").read_text())
cfg = json.loads((a.motion / "config.json").read_text())
for k, e in enumerate(record["events"]):
    side = e["side"]
    model = mujoco.MjModel.from_xml_path(str(a.motion / (side + "-model.xml")))
    data = mujoco.MjData(model)
    fit = np.load(a.grasps / f"grasp-{k:02d}.npz")
    H = fit["candidate_object_from_hand"][cfg["selected_grasps"][k]["candidate"]]
    f = e["contact_start"]
    target = np.load(e["field"])["T"][f] @ H
    pads = (np.asarray(e["anchors_object_local_m"]) - H[:3, 3]) @ H[:3, :3]
    target_points = (target[:3, :3] @ pads.T).T + target[:3, 3]
    hand = model.body("hand").id

    def residual(q):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        R = data.xmat[hand].reshape(3, 3)
        pos = data.xpos[hand]
        return np.r_[
            (pos - target[:3, 3]) * 10,
            ((R @ pads.T).T + pos - target_points).reshape(-1) * 10,
        ]

    q = np.load(a.motion / "joint-parameters.npz")[side][f]
    rng = np.random.default_rng(0)
    results = []
    for start in [
        q,
        *rng.uniform(model.jnt_range[:, 0], model.jnt_range[:, 1], (12, model.nq)),
    ]:
        r = least_squares(
            residual,
            start,
            bounds=(model.jnt_range[:, 0], model.jnt_range[:, 1]),
            max_nfev=300,
        )
        results.append(
            dict(
                error_mm=float(np.linalg.norm(residual(r.x)[:3]) * 100),
                q_deg=np.rad2deg(r.x).tolist(),
            )
        )
    print(
        side,
        k,
        "saved_error_mm",
        np.linalg.norm(residual(q)[:3]) * 100,
        "saved_q",
        np.rad2deg(q),
        "best",
        min(results, key=lambda x: x["error_mm"]),
        flush=True,
    )
