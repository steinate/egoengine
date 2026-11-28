"""Refine an object-relative grasp against the actual cup hulls and native Worker skin."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from contact_window import fk


def field(parts, spacing=0.0015):
    xyz = np.concatenate(parts)
    origin = xyz.min(0) - 0.045
    shape = np.ceil((xyz.max(0) + 0.045 - origin) / spacing).astype(int) + 1
    occupied = np.zeros(shape, bool)
    for v in parts:
        lo = np.floor((v.min(0) - origin) / spacing).astype(int)
        hi = np.ceil((v.max(0) - origin) / spacing).astype(int) + 1
        indices = tuple(slice(i, j) for i, j in zip(lo, hi))
        coords = np.moveaxis(np.indices(hi - lo), 0, -1).reshape(-1, 3)
        xyz = (coords + lo) * spacing + origin
        planes = ConvexHull(v).equations
        mask = np.ones(len(xyz), bool)
        for chunk in np.array_split(planes, max(1, len(planes) // 12)):
            keep = np.flatnonzero(mask)
            if not len(keep):
                break
            signed = np.einsum("ij,kj->ik", xyz[keep], chunk[:, :3]) + chunk[:, 3]
            mask[keep] = (signed <= 0).all(1)
        occupied[indices] |= mask.reshape(hi - lo)
    signed = (
        distance_transform_edt(~occupied) - distance_transform_edt(occupied)
    ) * spacing

    def sample(p):
        index = (p - origin) / spacing
        exterior = (
            np.linalg.norm(
                np.maximum.reduce([-index, index - (shape - 1), np.zeros_like(index)]),
                axis=1,
            )
            * spacing
        )
        return map_coordinates(signed, index.T, order=1, mode="nearest") + exterior

    return sample


def refine(args):
    sys.path.insert(0, str(args.pads))
    from worker_pads import fingers, FINGER_LOW, FINGER_HIGH

    rig = dict(np.load(args.rig))
    names = [n.split("/")[-1] for n in rig["names"]]
    wrist = names.index(args.side + "_Hand")

    class Skeleton:
        rest = rig["rest"]
        idx = staticmethod(names.index)

    skin = dict(np.load(args.skin))
    z = np.load(args.probe)
    sdf = field([v for k, v in z.items() if k.startswith("obj_")])
    ids, weights = skin["ids"], skin["weight"]
    dom = ids[np.arange(len(ids)), weights.argmax(1)]
    rng = np.random.default_rng(1107)
    tags = []
    sample = []
    for joint in np.unique(dom):
        name = names[joint]
        if "Forearm" in name:
            continue
        which = np.flatnonzero(dom == joint)
        ix = rng.choice(which, min(len(which), 24), replace=False)
        sample.extend(ix)
        tags.extend([name] * len(ix))
    sample = np.asarray(sample)
    tags = np.asarray(tags)
    pads = [
        np.flatnonzero(tags == args.side + "_" + n + "3")
        for n in ["Thumb", "Index", "Mid"]
    ]
    inp = json.loads(args.bank.read_text())
    out = []

    def local_skin(q):
        loc = fingers(Skeleton, args.side, q, rig["rest"])
        g = fk(loc[None], rig["parents"], np.eye(4))[0]
        h = (np.linalg.inv(g[wrist]) @ g)[ids[sample]]
        return (
            weights[sample, :, None]
            * (
                (h[..., :3, :3] @ skin["offset"][sample, ..., None])[..., 0]
                + h[..., :3, 3]
            )
        ).sum(1)

    for seed in inp:
        if seed["i"] not in args.grasps:
            continue
        H = np.array(seed["H"])
        q0 = np.asarray(seed["q"])

        # Translation in cm, rotation and finger variables in radians.
        def unpack(x):
            wrist_pose = H.copy()
            wrist_pose[:3, 3] += 0.01 * x[:3]
            wrist_pose[:3, :3] = Rotation.from_rotvec(x[3:6]).as_matrix() @ H[:3, :3]
            return wrist_pose, x[6:]

        def objective(x):
            w, q = unpack(x)
            points = local_skin(q) @ w[:3, :3].T + w[:3, 3]
            d = sdf(points)
            # Fit a patch of skin on each load-bearing digit. Penalize unintended
            # intrusion across all sampled phalanges and the palm.
            patches = [ix[np.argsort(d[ix])[:5]] for ix in pads]
            centers = np.array([points[ix].mean(0) for ix in patches])
            gradients = []
            for ix in patches:
                p = points[ix]
                gradient = np.array(
                    [
                        (sdf(p + ax * 0.0015) - sdf(p - ax * 0.0015)).mean() / 0.003
                        for ax in np.eye(3)
                    ]
                )
                gradients.append(gradient / max(np.linalg.norm(gradient), 0.05))
            axis = centers[0] - centers[1:].mean(0)
            axis /= max(np.linalg.norm(axis), 0.001)
            alignment = [
                np.maximum(0.5 - gradients[0] @ axis, 0),
                *[np.maximum(0.5 + gradients[j] @ axis, 0) for j in (1, 2)],
            ]
            return np.r_[
                np.minimum(d + 0.001, 0) * 520,
                np.concatenate([d[ix] + 0.0007 for ix in patches]) * 650,
                np.array(alignment) * 1.3,
                x[:3] * 0.12,
                x[3:6] * 0.4,
                (q - q0) * 0.32,
            ]

        x0 = np.r_[np.zeros(6), np.clip(q0, FINGER_LOW + 0.0001, FINGER_HIGH - 0.0001)]
        bound = np.r_[np.full(3, 3.0), np.full(3, 0.45)]
        fit = least_squares(
            objective,
            x0,
            bounds=(np.r_[-bound, FINGER_LOW], np.r_[bound, FINGER_HIGH]),
            max_nfev=30,
        )
        w, q = unpack(fit.x)
        out.append(dict(seed, H=w.tolist(), q=q.tolist(), patch_cost=float(fit.cost)))
        print(seed["i"], fit.cost, flush=True)
    args.out.write_text(json.dumps(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ["bank", "rig", "probe", "skin", "pads", "out"]:
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--side", choices=["L", "R"], required=True)
    p.add_argument("--grasps", nargs="+", type=int, required=True)
    refine(p.parse_args())
