"""Fit one bounded, opposed native hand pose to the actual item at pickup."""

from extract_mesh import ROOT, REG, RUN
import sys

sys.path.insert(0, str(RUN / "a1-microwave-family"))
from fingers import Finger
from joints import exp, logrot
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
import numpy as np
import open3d as o3


def unit(x):
    return x / max(1e-9, np.linalg.norm(x))


class Surface:
    def __init__(self, tri):
        self.vertices = tri.reshape(-1, 3)
        self.scene = o3.t.geometry.RaycastingScene(nthreads=1)
        self.scene.add_triangles(
            self.vertices.astype("f"),
            np.arange(len(self.vertices), dtype="uint32").reshape(-1, 3),
        )
        self.step = 0.002
        self.origin = self.vertices.min(0) - 0.035
        size = (
            np.ceil((self.vertices.max(0) + 0.035 - self.origin) / self.step).astype(
                int
            )
            + 1
        )
        grid = np.moveaxis(np.indices(size), 0, -1) * self.step + self.origin
        points = grid.astype("f")
        distance = self.scene.compute_distance(
            o3.core.Tensor(points), nthreads=1
        ).numpy()
        # Some scanned rubbish meshes have seams. A single parity ray gives isolated
        # false interiors in empty space. Vote across nonparallel directions and
        # explicitly exclude everything outside the CAD bounding box.
        inside_box = (
            (points >= self.vertices.min(0)) & (points <= self.vertices.max(0))
        ).all(-1)
        sample = points[inside_box]
        votes = np.zeros(len(sample), dtype=np.uint8)
        for direction in [
            (1, 0.31, 0.17),
            (-0.24, 1, 0.43),
            (0.47, -0.28, 1),
            (-1, -0.39, 0.71),
            (0.18, -1, -0.64),
        ]:
            rays = np.column_stack(
                (sample, np.broadcast_to(unit(np.array(direction)), sample.shape))
            ).astype("f")
            votes += (
                self.scene.count_intersections(o3.core.Tensor(rays), nthreads=1)
                .numpy()
                .astype(np.uint8)
                % 2
            )
        inside = np.zeros(distance.shape, bool)
        inside[inside_box] = votes >= 3
        self.field = np.where(inside, -distance, distance)

    def sdf(self, points):
        q = ((points - self.origin) / self.step).reshape(-1, 3)
        return ndimage.map_coordinates(
            self.field, q.T, order=1, mode="nearest", prefilter=False
        ).reshape(points.shape[:-1])

    def closest(self, p):
        return self.scene.compute_closest_points(
            o3.core.Tensor(p.astype("f")), nthreads=1
        )["points"].numpy()


def fit(h, l, g, s, b, model):
    mesh = np.load(RUN / "a1-joint-replan" / ("skin-" + s + ".npz"))
    surf = Surface(model["tri"])
    T = model["T"][b]
    inv = np.linalg.inv(T)
    W = inv @ g[b, h.idx(s + "_Hand")]
    fingers = [Finger(h, l[b : b + 1], mesh, i, s, True) for i in range(5)]
    q0 = np.concatenate([f.q[0] for f in fingers] + [np.zeros(6)])
    starts = np.r_[0, np.cumsum([f.q.shape[1] for f in fingers])]
    lo = np.r_[np.concatenate([f.lo for f in fingers]), [-0.13] * 3, [-1.30] * 3]
    hi = np.r_[np.concatenate([f.hi for f in fingers]), [0.13] * 3, [1.30] * 3]
    q0 = q0.clip(lo + 0.0001, hi - 0.0001)

    def fk(q):
        R = exp(q[:, -3:]) @ W[:3, :3]
        pos = W[:3, 3] + q[:, -6:-3]
        points = []
        ends = []
        mats = []
        for i, f in enumerate(fingers):
            v, rot, skin = f.fk(q[:, starts[i] : starts[i + 1]])
            tip = v[:, None] + np.zeros((len(q), 1, 3))
            vv = np.concatenate((tip, skin), 1) @ R.transpose(0, 2, 1) + pos[:, None]
            points.append(vv)
            ends.append(np.concatenate([vv[:, :1], vv[:, -len(f.probes[-1]) :]], 1))
            mats.append(rot)
        return points, ends, mats

    points, ends, _ = fk(q0[None])
    tips = np.array([v[0, 0] for v in ends])
    c = model["center"]
    p = surf.vertices
    axis = model["axes"][:, 0]
    dim = model["dims"]
    hull = ConvexHull(np.unique(p.round(5), axis=0))
    sph = np.pi ** (1 / 3) * (6 * hull.volume) ** (2 / 3) / hull.area
    kind = (
        "cylinder"
        if "/bottle_" in str(model["asset"])
        else "rounded" if sph > 0.925 and dim.min() / dim.max() > 0.60 else "irregular"
    )
    up = T[:3, :3].T @ np.array([0.0, 0.0, 1.0])
    # Opposing surface bands stay above the support plane. Keep the handed ordering of the fingers.
    across = tips[0] - tips[2:4].mean(0)
    across -= up * (across @ up)
    if kind == "cylinder":
        across = unit(np.cross(axis, up)) * np.sign(across @ np.cross(axis, up) or 1.0)
        along = axis * np.sign((tips[4] - tips[1]) @ axis or 1.0)
    else:
        across = unit(across)
        along = unit(np.cross(up, across)) * np.sign(
            (tips[4] - tips[1]) @ np.cross(up, across) or 1.0
        )
    span = np.ptp(p @ along)
    side = np.ptp(p @ across)
    pitch = min(0.016, span * (0.20 if kind == "cylinder" else 0.18))
    target = []
    for i, v in enumerate([-0.5, -1.45, -0.45, 0.55, 1.5]):
        center = c + along * v * pitch
        ray = (1 if not i else -1) * across
        if kind == "rounded":
            ray = unit(ray + along * v * 0.41 + up * (0.17 if i in (1, 4) else -0.08))
        # Select outward-facing surface samples on the preferred band, using the true CAD even for crumpled objects.
        d = p - center
        z = d @ up
        ax = d @ along
        ortho = d - (d @ ray)[:, None] * ray
        height = np.quantile((p - c) @ up, 0.43)
        cost = (
            (ortho**2).sum(1)
            + 2 * np.maximum(height - z, 0) ** 2
            + 0.8 * np.maximum(0.28 * side - d @ ray, 0) ** 2
        )
        if kind == "irregular":
            cost += 1.5 * (ax**2)
        ix = np.argmin(cost)
        target.append(p[ix])
    target = np.array(target)
    # A fitted wrist can move by more than 13 cm for a mislabeled track.
    target_shift = target.mean(0) - tips.mean(0)
    W[:3, 3] += target_shift
    qref = q0.copy()
    # Use a different finger posture prior for wrap, cup and opposed pads.
    sign = 1 if s == "R" else -1
    for i in range(1, 5):
        qref[starts[i] + 1 : starts[i + 1]] = (
            np.deg2rad(
                (
                    [42, 48, 25]
                    if kind == "cylinder"
                    else [37, 42, 21] if kind == "rounded" else [30, 39, 19]
                )
            )
            * sign
        )

    def residual(q):
        pts, distal, _ = fk(q)
        blocks = []
        for i, (v, end) in enumerate(zip(pts, distal)):
            delta = end - target[i]
            rank = np.argsort((delta**2).sum(-1), axis=1)[:, :3]
            pads = np.take_along_axis(delta, rank[:, :, None], axis=1)
            blocks.extend(
                [
                    pads.reshape(len(q), -1) * 65,
                    np.minimum(0, surf.sdf(v) - 0.0004) * 120,
                ]
            )
        blocks.extend(
            [
                (q[:, : starts[-1]] - qref[: starts[-1]]) * 0.075,
                q[:, -3:] * 0.17,
                q[:, -6:-3] * 1.6,
            ]
        )
        return np.concatenate(blocks, axis=1)

    step = 1e-5
    eye = np.eye(len(q0)) * step

    def jac(q):
        baseline = residual(q[None])[0]
        return ((residual(q + eye) - baseline) / step).T

    best = least_squares(
        lambda q: residual(q[None])[0],
        q0,
        jac=jac,
        bounds=(lo, hi),
        max_nfev=105,
        ftol=2e-5,
    )
    q = best.x
    _, _, mats = fk(q[None])
    grip = W.copy()
    grip[:3, :3] = exp(q[-3:]) @ W[:3, :3]
    grip[:3, 3] += q[-6:-3]
    js = sum([f.js for f in fingers], [])
    hand = np.concatenate([f.rest @ mat[0] for f, mat in zip(fingers, mats)])
    return (
        grip,
        js,
        hand,
        dict(
            kind=kind,
            sphericity=float(sph),
            targets_object_m=target.tolist(),
            axis=axis.tolist(),
            wrist_in_object=grip.tolist(),
            finger_joint_indices=js,
            finger_local_rotations=hand.tolist(),
        ),
    )
