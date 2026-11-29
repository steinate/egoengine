"""Headless adapter for official GrabNet CoarseNet + RefineNet inference.

Weights are mandatory. No random-network or geometric fallback is allowed.
Object units are metres; the official demo's optional object rescaling is NOT
used. Left hands are obtained by reflecting the object and the predicted hand.
"""

import argparse
import hashlib
import inspect
import json
import pickle
from pathlib import Path
import sys
import types

import numpy as np
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install_chamfer_adapter():
    """Exact K=1 Torch adapter for upstream's four-output ChamferDistance API.

    Avoids a separate PyTorch3D/CUDA extension. This changes nearest-neighbor
    implementation only, not either GrabNet network or refinement iterations.
    """

    class ChamferDistance(torch.nn.Module):
        def forward(self, x, y):
            # Chunk the query dimension to bound inference memory on 24 GB GPUs.
            def nearest(a, b):
                values, indices = [], []
                for block in a.split(256, dim=1):
                    d, i = torch.cdist(block, b).square().min(-1)
                    values.append(d)
                    indices.append(i)
                return torch.cat(values, 1), torch.cat(indices, 1)

            dx, ix = nearest(x, y)
            dy, iy = nearest(y, x)
            return dx, dy, ix, iy

    module = types.ModuleType("chamfer_distance")
    module.ChamferDistance = ChamferDistance
    sys.modules["chamfer_distance"] = module


def prepare_mano(source, output):
    """Convert this trusted legacy asset's Chumpy arrays without altering values."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    # Chumpy 0.70 predates NumPy 1.24 and Python 3.11. Local-process aliases only.
    for name, value in dict(
        bool=bool,
        int=int,
        float=float,
        complex=complex,
        object=object,
        unicode=str,
        str=str,
    ).items():
        if name not in np.__dict__:
            setattr(np, name, value)
    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec
    import chumpy

    with Path(source).open("rb") as f:
        data = pickle.load(f, encoding="latin1")
    converted = {
        k: np.asarray(v.r) if isinstance(v, chumpy.Ch) else v for k, v in data.items()
    }
    if np.asarray(converted["v_template"]).shape != (778, 3):
        raise ValueError("Expected the 778-vertex right MANO model")
    dest = output / "MANO_RIGHT.pkl"
    with dest.open("wb") as f:
        pickle.dump(converted, f, protocol=4)
    report = dict(
        source_sha256=sha(source),
        normalized_sha256=sha(dest),
        operation="Chumpy arrays to NumPy; geometry unchanged",
    )
    (output / "provenance.json").write_text(json.dumps(report, indent=2))
    return dest


class GrabNetPrior:
    def __init__(self, upstream, models, mano_model, device="cuda", batch=8):
        upstream, models = Path(upstream), Path(models)
        paths = [models / "coarsenet.pt", models / "refinenet.pt", Path(mano_model)]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                "Required trained models missing: " + ", ".join(missing)
            )
        from upstream import verify

        source_lock = verify(upstream, ["GrabNet", "MANO"])
        sys.path[:0] = [str(upstream / "GrabNet"), str(upstream / "MANO")]
        install_chamfer_adapter()
        import mano
        from grabnet.models.models import CoarseNet, RefineNet

        self.device, self.batch = device, batch
        self.coarse = CoarseNet().to(device).eval()
        self.refine = RefineNet().to(device).eval()
        for model, path in zip([self.coarse, self.refine], paths):
            state = torch.load(path, map_location="cpu", weights_only=True)
            # The official trainer registers its training MANO model on RefineNet.
            # Load every learned network tensor strictly, but use the supplied
            # MANO geometry/batch size instead of saved training-model buffers.
            state = {k: v for k, v in state.items() if not k.startswith("rhm_train.")}
            model.load_state_dict(state, strict=True)
        self.hand = (
            mano.load(
                str(mano_model), num_pca_comps=45, flat_hand_mean=True, batch_size=batch
            )
            .to(device)
            .eval()
        )
        self.refine.rhm_train = self.hand
        bps_path = upstream / "GrabNet/grabnet/configs/bps.npz"
        basis = np.load(bps_path)
        self.basis = torch.as_tensor(basis["basis"], device=device, dtype=torch.float32)
        self.provenance = dict(
            backend="official_GrabNet_CoarseNet_RefineNet",
            upstream=source_lock,
            weights={p.name: sha(p) for p in paths},
            bps_sha256=sha(bps_path),
            adapter_sha256=sha(__file__),
            object_scale=1.0,
            orientation_sampling="official demo Euler rotations, fixed shared seed, inverse-transform predictions",
            nearest_neighbor_adapter="exact_chunked_torch_cdist_K1",
            source_sha256={
                str(p.relative_to(upstream)): sha(p)
                for p in [
                    upstream / "GrabNet/grabnet/models/models.py",
                    upstream / "GrabNet/grabnet/tools/utils.py",
                    upstream / "MANO/mano/model.py",
                    upstream / "MANO/mano/lbs.py",
                ]
            },
        )

    @torch.no_grad()
    def generate(self, points, side, samples=64, seed=0):
        from grabnet.tools.utils import aa2rotmat, euler
        from grabnet.tools.train_tools import point2point_signed

        if samples % self.batch or side not in ("L", "R"):
            raise ValueError("Samples must be divisible by inference batch; side L/R")
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Invalid object point cloud")
        center = (points.min(0) + points.max(0)) / 2
        mirror = np.array([-1 if side == "L" else 1, 1, 1], dtype=np.float32)
        canonical = (points - center) * mirror
        obj = torch.as_tensor(canonical, device=self.device)
        # Official grab_new_objects.py samples object orientations as well as
        # latent codes. Decode in each rotated frame, then undo that rotation;
        # the scene/object trajectory itself is never rotated or rescaled.
        rotations = euler(np.random.RandomState(seed).random_sample((samples, 3)) * 360)
        out_vertices, out_joints = [], []
        for start in range(0, samples, self.batch):
            R = torch.as_tensor(
                rotations[start : start + self.batch], device=self.device
            )
            objects = obj[None] @ R.transpose(1, 2)
            bps = torch.cat(
                [
                    torch.cdist(x[None].expand(self.batch, -1, -1), objects)
                    .min(-1)
                    .values
                    for x in self.basis.reshape(-1, 3).split(256)
                ],
                1,
            )
            coarse = self.coarse.sample_poses(bps, seed=seed + start)
            vertices = self.hand(**coarse).vertices
            _, h2o, _ = point2point_signed(vertices, objects)
            refined = self.refine(
                h2o_dist=h2o.abs(),
                verts_object=objects,
                trans_rhand_f=coarse["transl"],
                global_orient_rhand_rotmat_f=aa2rotmat(coarse["global_orient"]).view(
                    -1, 3, 3
                ),
                fpose_rhand_rotmat_f=aa2rotmat(coarse["hand_pose"]).view(-1, 15, 3, 3),
            )
            hand = self.hand(**refined, return_tips=True)
            out_vertices.append((hand.vertices @ R).cpu().numpy() * mirror + center)
            out_joints.append((hand.joints @ R).cpu().numpy() * mirror + center)
        vertices, joints = np.concatenate(out_vertices), np.concatenate(out_joints)
        if not np.isfinite(vertices).all() or joints.shape != (samples, 21, 3):
            raise RuntimeError("Invalid GrabNet output")
        return dict(
            vertices=vertices,
            joints=joints,
            faces=self.hand.faces,
            object_center=center,
            mirror=mirror,
            sampled_object_rotations=rotations,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--mano", type=Path, required=True)
    p.add_argument("--prepare-mano", type=Path)
    p.add_argument("--contacts", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.prepare_mano:
        print(prepare_mano(a.mano, a.prepare_mano))
        return
    prior = GrabNetPrior(a.upstream, a.models, a.mano)
    a.output.mkdir(parents=True, exist_ok=False)
    for file in sorted(a.contacts.glob("*/contacts.json")):
        record = json.loads(file.read_text())
        dest = a.output / file.parent.name
        dest.mkdir()
        for i, event in enumerate(record.get("events", [])):
            try:
                field = np.load(event["field"])
                ijk = np.argwhere(abs(field["dist"]) < 0.0015)
                if not len(ijk):
                    raise ValueError("Empty object surface")
                ijk = ijk[
                    np.linspace(0, len(ijk) - 1, min(len(ijk), 10000)).astype(int)
                ]
                points = field["lo"] + ijk[:, ::-1] / (
                    np.array(field["dist"].shape[::-1]) - 1
                ) * (field["hi"] - field["lo"])
                result = prior.generate(points, event["side"])
                path = dest / f"prior-{i:02d}.npz"
                np.savez_compressed(path, **result)
                (dest / f"prior-{i:02d}.json").write_text(
                    json.dumps(
                        dict(
                            provenance=prior.provenance,
                            source_contacts_sha256=sha(file),
                            field_sha256=sha(event["field"]),
                            output_sha256=sha(path),
                            samples=len(result["joints"]),
                            seed=0,
                            status="candidates_only_not_contact_or_motion_validated",
                        ),
                        indent=2,
                    )
                )
                print(file.parent.name, i, "GrabNet candidates saved", flush=True)
            except Exception as exc:
                # Missing priors will fail this event's downstream fit explicitly;
                # other episodes still run, with no geometric/random fallback.
                (dest / f"prior-{i:02d}-failure.json").write_text(
                    json.dumps(
                        dict(error=repr(exc), source_contacts_sha256=sha(file)),
                        indent=2,
                    )
                )
                print(file.parent.name, i, "GrabNet FAILED", repr(exc), flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
