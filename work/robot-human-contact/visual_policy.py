"""Shared visual-demonstration tolerances, not a claim of force feasibility.

No task/episode branches. Joint ranges, velocity bounds and finger crossing
checks stay hard. Numeric screening always precedes full-video visual review.
"""

PROFILE = {
    "schema": "visual-demonstration/1",
    "penetration_review_mm": 8.0,
    "solver_penetration_mm": 7.0,
    "static_tip_surface_gap_mm": 4.0,
    "static_patch_gap_mm": 8.0,
    "active_pad_box_mm_per_axis": 5.0,
    "active_pad_error_mm": 10.0,
    "joint_limits_required": True,
    "velocity_limits_required": True,
    "finger_crossings_allowed": 0,
    "visual_review_required": True,
    "physical_force_validation_required": False,
    "task_overrides": False,
    "episode_overrides": False,
}
