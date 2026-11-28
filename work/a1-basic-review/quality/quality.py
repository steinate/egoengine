"""Metrics in metres, seconds and radians on Worker skin in its rendered coordinate frame."""

import json
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
LAYOUT = RUN / "a1-layout"
sys.path[:0] = [
    str(RUN / p) for p in ("a1-hoi-refinement", "human41", "a1-worker-contact")
]
from human_control import Human
from worker_pads import ARM_LOW, ARM_HIGH, FINGER_LOW, FINGER_HIGH, IDLE
from surface_skin import surface_skin
from solve_hoi import rotation, tensor


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def axis(k, x):
    return rotation(
        torch.nn.functional.one_hot(torch.tensor(k, device=x.device), 3) * x[..., None]
    )


def project_params(q):
    low, high = tensor(np.r_[ARM_LOW, FINGER_LOW]), tensor(np.r_[ARM_HIGH, FINGER_HIGH])
    q = torch.minimum(torch.maximum(q, low), high)
    s = q[:, 2:5]
    return torch.cat(
        (q[:, :2], s / (s.norm(dim=-1, keepdim=True) / 2.7).clamp(min=1), q[:, 5:]), 1
    )


class ArmSkin:
    def __init__(self, h, side, local, world, dense=True):
        self.h, self.side, self.sign = h, side, 1 if side == "R" else -1
        names = ["Clavicle", "Upperarm", "Forearm", "Hand"] + [
            name + str(i) for name in h.fingers for i in (1, 2, 3)
        ]
        self.js = [h.idx(side + "_" + j) for j in names]
        self.rest = tensor(h.rest[self.js, :3, :3])
        self.body = tensor(local)
        self.world = tensor(world)
        self.skin, dom, count = surface_skin(h, side, dense)
        # surface_skin prepends duplicate tip vertices. Drop these when reporting population metrics.
        self.dom = dom
        self.count = count
        skin = self.skin
        relevant = sorted(set(skin["ids"][skin["weight"] > 0].tolist()) | set(self.js))
        ancestors = set(relevant)
        for j in relevant:
            while h.parents[j] >= 0:
                j = int(h.parents[j])
                ancestors.add(j)
        self.order = sorted(ancestors)
        self.ids = {j: i for i, j in enumerate(self.order)}
        depth = {}
        for j in self.order:
            depth[j] = depth.get(h.parents[j], -1) + 1
        self.levels = [
            [j for j in self.order if depth[j] == d]
            for d in range(max(depth.values()) + 1)
        ]
        self.order = sum(self.levels, [])
        self.ids = {j: i for i, j in enumerate(self.order)}
        self.pidx = [[]] + [
            [self.levels[d - 1].index(h.parents[j]) for j in self.levels[d]]
            for d in range(1, len(self.levels))
        ]
        weights = skin["weight"]
        coeff = np.zeros((len(weights), len(self.order), 4), np.float32)
        for col in range(weights.shape[1]):
            ii = [self.ids.get(j, 0) for j in skin["ids"][:, col]]
            coeff[np.arange(len(ii)), ii, :3] += (
                weights[:, col, None] * skin["offset"][:, col]
            )
            coeff[np.arange(len(ii)), ii, 3] += weights[:, col]
        self.coeff = tensor(coeff.reshape(len(weights), -1).T.copy())
        self.basemat = self.body[:, self.order].clone()
        self.changed = [self.ids[j] for j in self.js]
        self.levelidx = [[self.ids[i] for i in level] for level in self.levels]

    def params(self):
        local = self.body[:, self.js, :3, :3].cpu().numpy()
        delta = self.rest.cpu().numpy().transpose(0, 2, 1) @ local
        R = lambda j: Rotation.from_matrix(delta[:, j])
        q = np.zeros((len(local), 26))
        q[:, :2] = R(0).as_euler("XZY")[:, :2]
        q[:, 2:5] = R(1).as_rotvec()
        q[:, 5] = R(2).as_euler("XYZ")[:, 0]
        q[:, 6:9] = R(3).as_euler("YXZ")
        s = self.sign
        q[:, 9:12] = R(4).as_euler("XYZ") * [1, s, s]
        for j in [5, 6]:
            q[:, j + 7] = s * R(j).as_euler("ZYX")[:, 0]
        for j, k in zip(range(7, 19, 3), range(14, 26, 3)):
            rr = delta[:, j]
            q[:, k] = np.arctan2(-rr[:, 1, 2], rr[:, 2, 2])
            q[:, k + 1] = s * np.arctan2(-rr[:, 0, 1], rr[:, 0, 0])
            q[:, k + 2] = s * R(j + 1).as_euler("ZYX")[:, 0]
        return tensor(q)

    def rotations(self, q):
        s = self.sign
        q0 = lambda k: q[:, k]
        mats = [
            axis(0, q0(0)) @ axis(2, q0(1)),
            rotation(q[:, 2:5]),
            axis(0, q0(5)),
            axis(1, q0(6)) @ axis(0, q0(7)) @ axis(2, q0(8)),
            axis(0, q0(9)) @ axis(1, s * q0(10)) @ axis(2, s * q0(11)),
            axis(2, s * q0(12)),
            axis(2, s * q0(13)),
        ]
        for k in range(14, 26, 3):
            mats.extend(
                [
                    axis(0, q0(k)) @ axis(2, s * q0(k + 1)),
                    axis(2, s * q0(k + 2)),
                    axis(2, s * 0.65 * q0(k + 2)),
                ]
            )
        return self.rest @ torch.stack(mats, 1)

    def vertices(self, indices=None, q=None, coef=None):
        m = self.basemat if indices is None else self.basemat[indices]
        if q is not None:
            m = m.clone()
            m[:, self.changed, :3, :3] = self.rotations(q)
        levels = []
        for li, pi in zip(self.levelidx, self.pidx):
            levels.append((levels[-1][:, pi] if pi else self.world) @ m[:, li])
        g = torch.cat(levels, 1)
        v = g[:, :, :3].transpose(1, 2).reshape(len(m), 3, -1) @ (
            self.coeff if coef is None else coef
        )
        return v.transpose(1, 2), g

    def deviation(self):
        q = project_params(self.params())
        rel = self.rotations(q).transpose(-1, -2) @ self.body[:, self.js, :3, :3]
        trace = rel.diagonal(dim1=-2, dim2=-1).sum(-1)
        return torch.acos(((trace - 1) / 2).clamp(-1, 1)) * 180 / np.pi


def table_frame(fit):
    c = tensor(fit["table_corners"])
    return c[0], torch.stack((c[1] - c[0], c[2] - c[0]))


def table_distance(v, fit):
    # Signed distance to finite horizontal footprint extruded down to the floor.
    c, edge = table_frame(fit)
    lens = edge.norm(dim=1)
    uv = (v - c) @ (edge / lens[:, None]).T
    xy = torch.maximum(-uv, uv - lens)
    return torch.cat([xy, (v[..., 2] - c[2])[..., None]], -1).max(-1).values


def audit(h, key, candidate=False):
    dr = LAYOUT / key
    fit = read(dr / "fit.json")
    source = HERE / key / "worker.npz" if candidate else dr / "worker.npz"
    with np.load(source) as data:
        w, l = data["world_transform"], data["local"]
    r = {}
    for side in "LR":
        a = ArmSkin(h, side, l, w)
        dev = a.deviation()
        allmin = []
        for i in range(0, len(l), 32):
            v, _ = a.vertices(slice(i, i + 32))
            allmin.extend(table_distance(v, fit).min(1).values.cpu().tolist())
        allmin = np.array(allmin)
        r[side] = dict(
            first_clearance_mm=round(1000 * float(allmin[0]), 2),
            opening_clearance_mm=round(1000 * float(allmin[:9].min()), 2),
            worst_table_mm=round(1000 * float(allmin.min()), 2),
            table_fail_frames=int((allmin < -0.002).sum()),
            worst_frame=int(allmin.argmin()),
            arm_manifold_error_deg=round(float(dev[:, :4].max()), 2),
            finger_manifold_error_deg=round(float(dev[:, 4:].max()), 2),
            arm_off_model_frames=int((dev[:, :4].max(1).values > 3).sum()),
        )
    write(HERE / key / ("candidate-audit.json" if candidate else "baseline.json"), r)
    return r


if __name__ == "__main__":
    h = Human()
    for row in read(LAYOUT / "tasks.json"):
        key = row["key"]
        if len(sys.argv) > 1 and key not in sys.argv:
            continue
        print(key, audit(h, key), flush=True)
