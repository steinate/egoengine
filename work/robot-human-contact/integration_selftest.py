"""Dependency and embodiment tests; never counted as a successful task clip."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--mano", type=Path, required=True)
    p.add_argument("--coarse-motion", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frames", type=int, default=72)
    a = p.parse_args()
    if a.frames < 65:
        p.error("Use at least 65 frames to exercise a stitched window boundary")
    a.output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(a.upstream / "GrabNet"), str(a.upstream / "MANO")]
    from grabnet_prior import install_chamfer_adapter, GrabNetPrior

    install_chamfer_adapter()
    from chamfer_distance import ChamferDistance
    import mano
    import mujoco
    from whole_body import build
    from hoi_backend import solve

    x = torch.tensor([[[0.0, 0, 0], [2.0, 0, 0]]], requires_grad=True)
    y = torch.tensor([[[0.25, 0, 0], [3.0, 0, 0]]])
    dx, dy, ix, iy = ChamferDistance()(x, y)
    assert ix.tolist() == [[0, 1]] and iy.tolist() == [[0, 1]]
    assert torch.allclose(dx, torch.tensor([[0.0625, 1.0]]))
    (dx.sum() + dy.sum()).backward()
    assert torch.isfinite(x.grad).all()
    try:
        GrabNetPrior(a.upstream, a.output / "nonexistent_weights", a.mano)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Missing weights must never run random inference")
    hand = mano.load(
        str(a.mano), num_pca_comps=45, flat_hand_mean=True, batch_size=8
    ).to("cuda")
    output = hand(return_tips=True)
    assert output.vertices.shape == (8, 778, 3) and output.joints.shape == (8, 21, 3)
    assert torch.isfinite(output.vertices).all()
    report = dict(
        mano_vertices=778,
        mano_joints=21,
        torch_knn_values_gradients=True,
        absent_weights_rejected=True,
        task_success=False,
        synthetic_frames=a.frames,
        timestamp_fixture="float32 30 fps with 30-second origin",
        tests=[],
    )
    for source in sorted(a.coarse_motion.iterdir()):
        if not (source / "config.json").exists():
            continue
        cfg = json.loads((source / "config.json").read_text())
        model, indices, _, xml = build(source, sorted(cfg["arms"]))
        # Feasible generated joint path only tests solver/FK integration.
        # It is deliberately NOT labelled as a robot task execution.
        n = a.frames
        q = np.tile(model.jnt_range.mean(1), (n, 1))
        q[:, :3] = 0
        data = mujoco.MjData(model)
        targets = {s: [] for s in indices}
        for pose in q:
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            for s in indices:
                idx = model.body(s + "_hand").id
                T = np.eye(4)
                T[:3, 3] = data.xpos[idx]
                T[:3, :3] = data.xmat[idx].reshape(3, 3)
                targets[s].append(T)
        targets = {s: np.array(v) for s, v in targets.items()}
        dest = a.output / source.name
        dest.mkdir()
        # Exercise the factored moving-field and support constraints, not just
        # an unconstrained joint fit. This sphere is deliberately far from the
        # stationary hand; real task collision quality is checked separately.
        lo, hi = np.full(3, -0.1), np.full(3, 0.1)
        zz, yy, xx = np.meshgrid(*[np.linspace(-0.1, 0.1, 9)] * 3, indexing="ij")
        field_pose = np.tile(np.eye(4), (n, 1, 1))
        field_pose[:, :3, 3] = [4.0, 4.0, 4.0]
        field_pose[:, 0, 3] += np.arange(n) * 0.001
        field_path = dest / "synthetic-field.npz"
        np.savez(
            field_path,
            lo=lo,
            hi=hi,
            dist=np.sqrt(xx**2 + yy**2 + zz**2) - 0.05,
            T=field_pose,
        )
        pads = {s: np.tile([[0.02, 0, 0], [-0.02, 0, 0]], (n, 1, 1)) for s in targets}
        for points in pads.values():
            points[n // 2 :, :, 1] += 0.01
        solved, windows = solve(
            a.upstream / "hoi-retarget",
            model,
            xml,
            q,
            (30.0 + np.arange(n) / 30).astype(np.float32),
            targets,
            SimpleNamespace(
                samples={s + "_hand": points for s, points in pads.items()},
                field_paths=[field_path],
                supports=[np.array([[3.0, 3.0, 3.0], [3.2, 3.2, 3.2]])],
            ),
            dest,
            contact_pads=pads,
            contact_active={
                s: (np.arange(n) >= 10) & (np.arange(n) < n - 10) for s in targets
            },
        )
        error = float(np.max(abs(solved - q)))
        assert error < 0.005, (source.name, error)
        assert len(windows) >= 2 and all(w["status"] == "solved" for w in windows)
        report["tests"].append(
            dict(source_model=source.name, parameter_error_max=error, windows=windows)
        )
        print("OFFICIAL_HOI_SMOKE", source.name, error, flush=True)
    if not report["tests"]:
        raise RuntimeError("No Worker model tested")
    (a.output / "report.json").write_text(json.dumps(report, indent=2))
    print(
        "INTEGRATION_TESTS_PASS; no trained grasp inference or task acceptance",
        flush=True,
    )


if __name__ == "__main__":
    main()
