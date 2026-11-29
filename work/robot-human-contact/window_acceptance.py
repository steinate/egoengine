"""Numerical gate for budget-limited solver candidates, never visual approval."""

import numpy as np
from visual_policy import PROFILE


def check_candidate(q, dt, lower, upper, velocity, scene_margin, contact_error):
    q = np.asarray(q)
    if not np.isfinite(q).all():
        return dict(passed=False, reason="nonfinite")
    if len(dt) != len(q) - 1 or np.any(np.asarray(dt) <= 0):
        raise ValueError("Invalid source window time deltas")
    violation = max(0.0, float(np.max(lower - q)), float(np.max(q - upper)))
    if len(dt):
        violation = max(
            violation,
            float(
                np.max(np.abs(np.diff(q, axis=0)) - np.asarray(dt)[:, None] * velocity)
            ),
        )
    gap = 0.0
    for i, pose in enumerate(q):
        margin, error = float(scene_margin(i, pose)), float(contact_error(i, pose))
        if not np.isfinite(margin) or not np.isfinite(error):
            return dict(passed=False, reason="nonfinite_geometry")
        violation = max(violation, -margin)
        gap = max(gap, error)
    return dict(
        passed=violation <= 1e-5 and gap <= PROFILE["active_pad_error_mm"] / 1000,
        max_constraint_violation=violation,
        max_active_pad_error_m=gap,
        constraint_tolerance=1e-5,
        contact_tolerance_m=PROFILE["active_pad_error_mm"] / 1000,
        full_skin_and_visual_review_required=True,
    )


def bounded_warm_start(q, dt, lower, upper, velocity, pin_frames):
    """Project only a numerical seed; keep the previous accepted overlap exact."""
    for i in range(pin_frames, len(q)):
        low, high = lower.copy(), upper.copy()
        if i:
            low = np.maximum(low, q[i - 1] - dt[i] * velocity)
            high = np.minimum(high, q[i - 1] + dt[i] * velocity)
        if np.any(low > high + 1e-5):
            raise ValueError("Pinned overlap violates joint bounds")
        q[i] = np.clip(q[i], low, high)


def selftest():
    # Feasible path, joint-bound violation, excessive frame velocity, scene
    # penetration, loss of contact, NaN: none may be hidden by solver status.
    q = np.zeros((5, 2))
    dt = np.full(4, 1 / 30)
    lower, upper, velocity = np.full(2, -0.1), np.full(2, 0.1), np.ones(2)
    check = lambda x, margin=0.01, gap=0.002: check_candidate(
        x, dt, lower, upper, velocity, lambda i, p: margin, lambda i, p: gap
    )
    assert check(q)["passed"]
    discontinuous = q.copy()
    discontinuous[3:] = 0.09
    pinned = discontinuous[:3].copy()
    bounded_warm_start(discontinuous, np.full(5, 1 / 30), lower, upper, velocity, 3)
    assert np.array_equal(discontinuous[:3], pinned)
    assert check(discontinuous)["passed"]
    bad = q.copy()
    bad[:, 0] = 0.11
    assert not check(bad)["passed"]
    bad = q.copy()
    bad[2, 0] = 0.05
    assert not check(bad)["passed"]
    assert not check(q, margin=-0.001)["passed"]
    assert not check(q, gap=0.02)["passed"]
    bad = q.copy()
    bad[0, 0] = np.nan
    assert not check(bad)["passed"]
    assert not check(q, gap=np.nan)["passed"]
    print(
        "Budget candidate guard: valid accepted; bounds, velocity, collision, detached and nonfinite rejected"
    )


if __name__ == "__main__":
    selftest()
