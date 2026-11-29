"""Native-skin collision witnesses for bounded, task-independent NLP retries.

All vertices are checked against the unchanged source fields/support boxes.
A small active set keeps the differentiable solver sparse; omitted collisions
become constraints on the next attempt. This is not final mesh/visual approval.
"""

import numpy as np
from geometry import field_data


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
    def __init__(self, robot, surface, count=48):
        self.robot, self.surface = robot, surface
        self.fields = [field_data(p) for p in surface.field_paths]
        self.counts = {b: min(count, x.shape[1]) for b, x in surface.samples.items()}
        self.indices = {
            b: np.tile(np.arange(self.counts[b]), (len(x), 1))
            for b, x in surface.samples.items()
        }
        self.pending = {}

    def distances(self, body, frame, q):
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
        return np.min(distances, axis=0) if distances else np.ones(len(xyz))

    def select(self, qs, start):
        for t, q in enumerate(qs):
            f = start + t
            for b in self.surface.samples:
                self.indices[b][f] = select_indices(
                    self.distances(b, f, q),
                    self.pending.get((b, f), []),
                    self.counts[b],
                )

    def review(self, qs, start):
        worst, failed = 0.0, 0
        for t, q in enumerate(qs):
            f = start + t
            for b in self.surface.samples:
                d = self.distances(b, f, q)
                if not np.isfinite(d).all():
                    raise ValueError("Nonfinite full native skin distances")
                worst = max(worst, -float(d.min()))
                ids = np.flatnonzero(d < -0.004)
                if len(ids):
                    failed += 1
                    self.pending[(b, f)] = list(
                        set(self.pending.get((b, f), [])) | set(ids.tolist())
                    )
        return dict(
            passed=failed == 0, max_depth_mm=worst * 1000, failed_hand_frames=failed
        )


def selftest():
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
    print("Collision witnesses: omitted deep vertices selected; unique and bounded")


if __name__ == "__main__":
    selftest()
