"""Native-skin collision witnesses for bounded, task-independent NLP retries.

All vertices are checked against the unchanged source fields/support boxes.
A small active set keeps the differentiable solver sparse; omitted collisions
become constraints on the next attempt. This is not final mesh/visual approval.
"""

import numpy as np
from geometry import field_data
from visual_policy import PROFILE


def select_indices(distance, previous, count):
    distance = np.asarray(distance)
    if not np.isfinite(distance).all():
        raise ValueError("Nonfinite skin distance")
    count = min(count, len(distance))
    # Keep the deepest prior witnesses, then fill with closest current vertices.
    fixed = sorted(set(previous), key=lambda i: distance[i])[: count // 2]
    nearest = np.argsort(distance)
    selected = fixed + [int(i) for i in nearest if i not in set(fixed)]
    return np.asarray(selected[:count], dtype=int)


class CollisionWitnesses:
    def __init__(self, robot, surface, count=24):
        self.robot, self.surface = robot, surface
        self.fields = [field_data(p) for p in surface.field_paths]
        self.counts = {b: min(count, x.shape[1]) for b, x in surface.samples.items()}
        self.indices = {
            b: np.tile(np.arange(self.counts[b]), (len(x), 1))
            for b, x in surface.samples.items()
        }
        self.defaults = getattr(
            surface,
            "default_indices",
            {
                b: np.linspace(0, x.shape[1] - 1, self.counts[b]).astype(int)
                for b, x in surface.samples.items()
            },
        )
        self.pending = {}
        self.active_fields = {}
        self.pending_fields = {}
        from support_witness import SupportWitnesses

        self.support_mesh = SupportWitnesses(
            getattr(surface, "support_meshes", []),
            getattr(surface, "hand_triangles", {}),
        )

    def distances(self, body, frame, q, separate=False):
        p = np.asarray(self.robot.world_pos(body, q)).ravel()
        R = np.asarray(self.robot.world_rotmat(body, q))
        xyz = self.surface.samples[body][frame] @ R.T + p
        distances = []
        for transforms, sdf in self.fields:
            T = transforms[frame]
            distances.append(sdf(((xyz - T[:3, 3]) @ T[:3, :3]) * 1000) * 0.001)
        for low, high in self.surface.supports:
            box = abs(xyz - (low + high) / 2) - (high - low) / 2
            distances.append(
                np.linalg.norm(box.clip(0), axis=1) + box.max(1).clip(max=0)
            )
        if separate:
            return np.asarray(distances) if distances else np.ones((1, len(xyz)))
        return np.min(distances, axis=0) if distances else np.ones(len(xyz))

    def select(self, qs, start):
        for t, q in enumerate(qs):
            f = start + t
            active = set(self.active_fields.get(f, [])) | set(
                self.pending_fields.get(f, [])
            )
            for b in self.surface.samples:
                all_d = self.distances(b, f, q, separate=True)
                active.update(
                    np.flatnonzero(
                        all_d[: len(self.fields)].min(axis=1) < 0.05
                    ).tolist()
                )
                pending = self.pending.get((b, f), [])
                if not pending:
                    self.indices[b][f] = self.defaults[b]
                else:
                    d = self.distances(b, f, q)
                    chosen = sorted(set(pending), key=lambda i: d[i])[
                        : self.counts[b] // 2
                    ]
                    chosen += [int(i) for i in self.defaults[b] if i not in set(chosen)]
                    self.indices[b][f] = chosen[: self.counts[b]]
            self.active_fields[f] = sorted(active)

    def review(self, qs, start):
        worst, failed = 0.0, 0
        for t, q in enumerate(qs):
            f = start + t
            for b in self.surface.samples:
                all_d = self.distances(b, f, q, separate=True)
                d = all_d.min(axis=0)
                missing = np.flatnonzero(
                    all_d[: len(self.fields)].min(axis=1)
                    < -PROFILE["penetration_review_mm"] / 1000
                )
                self.pending_fields[f] = list(
                    set(self.pending_fields.get(f, [])) | set(missing.tolist())
                )
                if not np.isfinite(d).all():
                    raise ValueError("Nonfinite full native skin distances")
                worst = max(worst, -float(d.min()))
                ids = np.flatnonzero(d < -PROFILE["penetration_review_mm"] / 1000)
                if len(ids):
                    failed += 1
                    self.pending[(b, f)] = list(
                        set(self.pending.get((b, f), [])) | set(ids.tolist())
                    )
        xyz = (
            {
                body: np.stack(
                    [
                        self.surface.samples[body][start + t]
                        @ np.asarray(self.robot.world_rotmat(body, q)).T
                        + np.asarray(self.robot.world_pos(body, q)).ravel()
                        for t, q in enumerate(qs)
                    ]
                )
                for body in self.surface.samples
            }
            if self.support_mesh.meshes
            else {}
        )
        mesh_review = self.support_mesh.review(xyz, start)
        return dict(
            passed=failed == 0 and mesh_review["passed"],
            max_depth_mm=worst * 1000,
            failed_hand_frames=failed,
            source_support_mesh=mesh_review,
        )


def selftest():
    from types import SimpleNamespace

    # Previously unsampled deep vertices must enter the next active set;
    # retained witnesses may not duplicate indices or displace all new points.
    d = np.ones(100)
    d[[91, 92, 93]] = [-0.009, -0.007, -0.005]
    ids = select_indices(d, [1, 1, 2], 12)
    assert len(set(ids)) == 12 and {91, 92, 93, 1, 2} <= set(ids)
    assert len(select_indices(d[:2], [], 48)) == 2
    try:
        select_indices([np.nan], [], 1)
    except ValueError:
        pass
    else:
        raise AssertionError("Nonfinite distances accepted")
    # A field omitted by broad phase must still be caught by the full review
    # and become an explicit constraint on the next solve.
    robot = SimpleNamespace(
        world_pos=lambda b, q: q[:3], world_rotmat=lambda b, q: np.eye(3)
    )
    surface = SimpleNamespace(
        samples={"hand": np.zeros((2, 3, 3))}, field_paths=[], supports=[]
    )
    witness = CollisionWitnesses(robot, surface)
    T = np.tile(np.eye(4), (2, 1, 1))
    T[:, 0, 3] = 2
    witness.fields = [(T, lambda x: np.linalg.norm(x, axis=1) - 50)]
    q = np.zeros((2, 3))
    witness.select(q, 0)
    assert witness.active_fields == {0: [], 1: []}
    q[:, 0] = 2
    assert not witness.review(q, 0)["passed"]
    witness.select(q, 0)
    assert witness.active_fields == {0: [0], 1: [0]}
    print("Collision witnesses: omitted deep vertices selected; unique and bounded")


if __name__ == "__main__":
    selftest()
