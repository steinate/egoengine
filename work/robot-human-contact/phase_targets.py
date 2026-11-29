"""Continuous human wrist targets from robot reference and fixed object holds."""

import numpy as np
from scipy.spatial.transform import Rotation


def targets(reference, events):
    reference = np.asarray(reference)
    n = len(reference)
    events = sorted(events, key=lambda e: e["contact_start"])
    if not events:
        raise ValueError("Need at least one source contact")
    last_end = 0
    approach = []
    for e in events:
        b, end = e["contact_start"], e["end_exclusive"]
        if not last_end <= b < end <= n or len(e["T"]) != n:
            raise ValueError("Invalid or overlapping source contact windows")
        approach.append(np.linalg.inv(reference[b]) @ e["T"][b] @ e["H"])
        last_end = end
    result = reference @ approach[0]
    for k, e in enumerate(events):
        b, end = e["contact_start"], e["end_exclusive"]
        result[b:end] = e["T"][b:end] @ e["H"]
        release = np.linalg.inv(reference[end - 1]) @ result[end - 1]
        next_start = events[k + 1]["contact_start"] if k + 1 < len(events) else n
        for f in range(end, next_start):
            offset = release.copy()
            if k + 1 < len(events):
                a = (f - end) / max(1, next_start - end)
                a = a**3 * (10 - 15 * a + 6 * a * a)
                target = approach[k + 1]
                offset[:3, 3] = (1 - a) * release[:3, 3] + a * target[:3, 3]
                vec = Rotation.from_matrix(
                    release[:3, :3].T @ target[:3, :3]
                ).as_rotvec()
                offset[:3, :3] = (
                    release[:3, :3] @ Rotation.from_rotvec(a * vec).as_matrix()
                )
            result[f] = reference[f] @ offset
    return result


def selftest():
    ref = np.tile(np.eye(4), (12, 1, 1))
    obj = ref.copy()
    obj[3:7, 0, 3] = [0.1, 0.11, 0.12, 0.13]
    obj[3:7, :3, :3] = Rotation.from_euler(
        "z", [0, 5, 10, 15], degrees=True
    ).as_matrix()
    H = np.eye(4)
    H[1, 3] = 0.04
    ev = dict(contact_start=3, end_exclusive=7, T=obj, H=H)
    out = targets(ref, [ev])
    assert np.array_equal(out[3:7], obj[3:7] @ H)
    assert np.allclose(out[7], out[6]), "Release reintroduced stale grasp offset"
    ref[8:, 2, 3] = 0.01
    out = targets(ref, [ev])
    assert np.allclose(out[8, :3, 3] - out[7, :3, 3], [0, 0, 0.01])
    # Global coordinate changes must commute with target generation.
    W = np.eye(4)
    W[:3, :3] = Rotation.from_euler("z", 0.3).as_matrix()
    W[0, 3] = 2
    moved = targets(W @ ref, [dict(ev, T=W @ obj)])
    assert np.allclose(moved, W @ out)
    print(
        "Phase targets: exact held path, continuous release, source retreat and coordinate equivariance"
    )


if __name__ == "__main__":
    selftest()


def neutral_transitions(goals, neutral, events, times, support_top=None):
    """Human free-space rest; exact original targets throughout every hold.

    Robot home poses can lie next to the human camera or inside its shoulder.
    Blend to/from the rig's neutral hand only outside source contact intervals.
    The source free path remains a guide, with a common smooth time weight.
    """
    from motion_policy import (
        APPROACH_SECONDS,
        RETREAT_SECONDS,
        APPROACH_SUPPORT_CLEARANCE_M,
    )

    result = np.asarray(goals).copy()
    times = np.asarray(times)
    influence = np.zeros(len(result))
    held = np.zeros(len(result), dtype=bool)
    for e in events:
        b, end = e["contact_start"], e["end_exclusive"]
        before = np.clip((times - times[b] + APPROACH_SECONDS) / APPROACH_SECONDS, 0, 1)
        after = np.clip(1 - (times - times[end - 1]) / RETREAT_SECONDS, 0, 1)
        w = np.minimum(before, after)
        influence = np.maximum(influence, w * w * w * (10 - 15 * w + 6 * w * w))
        held[b:end] = True
    influence[held] = 1
    free = np.flatnonzero(~held)
    if len(free):
        w = influence[free]
        result[free, :3, 3] = (1 - w[:, None]) * neutral[:3, 3] + w[:, None] * result[
            free, :3, 3
        ]
        rv = Rotation.from_matrix(neutral[:3, :3].T @ result[free, :3, :3]).as_rotvec()
        result[free, :3, :3] = (
            neutral[:3, :3] @ Rotation.from_rotvec(w[:, None] * rv).as_matrix()
        )
    if support_top is not None:
        # Lift beside the table before traversing its edge. A straight blend
        # from an arms-down hand otherwise asks the IK to pass through the slab.
        hover = neutral[:3, 3].copy()
        hover[2] = max(hover[2], support_top + APPROACH_SUPPORT_CLEARANCE_M)
        ordered = sorted(events, key=lambda e: e["contact_start"])

        def smooth(a):
            a = np.clip(a, 0, 1)
            return a**3 * (10 - 15 * a + 6 * a * a)

        for k, e in enumerate(ordered):
            end = e["end_exclusive"]
            next_start = (
                ordered[k + 1]["contact_start"] if k + 1 < len(ordered) else len(times)
            )
            origin = np.asarray(goals)[end - 1, :3, 3]
            raised = origin.copy()
            raised[2] = max(raised[2], hover[2])
            for f in range(end, next_start):
                phase = (times[f] - times[end - 1]) / RETREAT_SECONDS
                if phase < 0.25:
                    a = smooth(phase / 0.25)
                    point = (1 - a) * origin + a * raised
                elif phase < 0.75:
                    a = smooth((phase - 0.25) / 0.5)
                    point = (1 - a) * raised + a * hover
                else:
                    a = smooth((phase - 0.75) / 0.25)
                    point = (1 - a) * hover + a * neutral[:3, 3]
                result[f, :3, 3] = point
        previous_end = 0
        for e in ordered:
            b, end = e["contact_start"], e["end_exclusive"]
            gap = times[b] - times[previous_end]
            clearance_time = min(RETREAT_SECONDS, 0.35 * gap) if previous_end else 0
            start_time = max(
                times[previous_end] + clearance_time, times[b] - APPROACH_SECONDS
            )
            span = max(times[b] - start_time, 1e-6)
            first = min(b, int(np.searchsorted(times, start_time)))
            origin = result[first, :3, 3].copy()
            lift = origin.copy()
            lift[2] = max(lift[2], hover[2])
            for f in range(first, b):
                phase = np.clip((times[f] - start_time) / span, 0, 1)
                if phase < 0.4:
                    a = smooth(phase / 0.4)
                    result[f, :3, 3] = (1 - a) * origin + a * lift
                else:
                    a = smooth((phase - 0.4) / 0.6)
                    result[f, :3, 3] = (1 - a) * lift + a * np.asarray(goals)[f, :3, 3]
            previous_end = end
    assert np.array_equal(result[held], np.asarray(goals)[held])
    return result
