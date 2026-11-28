"""Measure both versions on the same commanded support windows, with actual skinned fingers."""

from extract_mesh import RUN, REG, ROOT, read, write, Rig, skin_points
from grip import Surface
from joints import logrot, measure
from joint_axes import evaluate
from scipy.ndimage import gaussian_filter1d
import sys, numpy as np


def assess(k):
    dr = ROOT / "final" / k
    recipe = read(dr / "recipe.json")
    h = Rig(RUN)
    old = np.load(ROOT / "seed" / k / "worker.npz")
    new = np.load(dr / "worker.npz")
    for a in old.files:
        if a != "local":
            np.testing.assert_array_equal(old[a], new[a])
    np.testing.assert_array_equal(old["local"][:, :, :3, 3], new["local"][:, :, :3, 3])
    before, after = [h.fk(d["local"], d["world_transform"]) for d in [old, new]]
    t = np.load(REG / k / "views/tasks/extrinsics.npz")["timestamp_s"]
    qa = {}
    for e in recipe["events"]:
        model = np.load(ROOT / "profiles" / k / (e["object"] + ".npz"))
        surf = Surface(model["tri"])
        s = e["side"]
        j = h.idx(s + "_Hand")
        b = e["start"]
        end = e["end_exclusive"]
        inv = np.linalg.inv(model["T"])
        mesh = np.load(RUN / "a1-joint-replan" / ("skin-" + s + ".npz"))
        dom = mesh["dom"]
        gr = []
        for label, g in [("before", before), ("after", after)]:
            jitter = (
                np.linalg.norm(np.diff(g[:, j, :3, 3], n=2, axis=0), axis=-1) * 1000
            )
            speed = logrot(g[:-1, j, :3, :3].transpose(0, 2, 1) @ g[1:, j, :3, :3])
            omega = np.linalg.norm(np.diff(speed, axis=0), axis=1) * 180 / np.pi
            chunks = []
            for i in range(b, end, 12):
                ee = min(i + 12, end)
                p = skin_points(RUN, s, g[i:ee], slice(None))
                p = p @ inv[i:ee, :3, :3].transpose(0, 2, 1) + inv[i:ee, None, :3, 3]
                dis = surf.sdf(p)
                per = []
                for ix, name in enumerate(["Thumb", "Index", "Mid", "Ring", "Pinky"]):
                    mask = dom == h.idx(s + "_" + name + "3")
                    # Require a patch close to the selected finger's side, plus contact with the CAD.
                    near = (
                        np.linalg.norm(
                            p[:, mask] - np.array(e["targets_object_m"])[ix], axis=-1
                        )
                        < 0.019
                    )
                    per.append(np.min(np.where(near, abs(dis[:, mask]), 1.0), axis=1))
                dd = np.stack(per, 1)
                chunks.append(np.c_[np.maximum(0, -dis.min(1)), dd])
            a = np.concatenate(chunks) * 1000
            opposed = (a[:, 1] < 4.5) & ((a[:, 2:] < 4.5).sum(1) >= 2)
            gr.append(
                dict(
                    label=label,
                    wrist_acc_p95_mm_frame2=float(np.percentile(jitter, 95)),
                    wrist_acc_peak_mm_frame2=float(jitter.max()),
                    wrist_ang_acc_p95_deg_frame2=float(np.percentile(omega, 95)),
                    peak_penetration_mm=float(a[:, 0].max()),
                    p95_penetration_mm=float(np.percentile(a[:, 0], 95)),
                    opposed_thumb_two_fingers=float(opposed.mean()),
                    wrist_step_deg=float(
                        np.rad2deg(np.linalg.norm(speed, axis=1)).max()
                    ),
                )
            )
            np.savez_compressed(
                dr / (e["object"] + "-" + label + "-contact.npz"),
                frame=np.arange(b, end),
                skin_depth_mm=a[:, 0],
                pad_gap_mm=a[:, 1:],
                opposed=opposed,
            )
        qa[e["object"]] = gr
    qa["joint_excess"] = float(np.max(measure(h, new["local"], t)[0] - h.cap))
    qa["axis_excess"] = max(
        v["max_excess_deg"] for v in evaluate(h, new["local"]).values()
    )
    write(dr / "audit.json", qa)
    print(
        k,
        [
            (
                name,
                [round(i["opposed_thumb_two_fingers"], 2) for i in v],
                [round(i["peak_penetration_mm"], 1) for i in v],
                [round(i["wrist_acc_p95_mm_frame2"], 2) for i in v],
            )
            for name, v in qa.items()
            if isinstance(v, list)
        ],
        qa["joint_excess"],
        qa["axis_excess"],
        flush=True,
    )


if __name__ == "__main__":
    assess(sys.argv[1])
