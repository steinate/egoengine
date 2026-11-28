"""Mink collision Jacobians with explicit recovery for penetrating IK seeds.

Upstream CollisionAvoidanceLimit sets h=0 once distance is below the safety
margin: it prevents further approach but does not push an already penetrating
seed out. Retargeting needs that separate recovery step. No library patching.
"""

import mink, mujoco


class RecoveringCollisionLimit(mink.CollisionAvoidanceLimit):
    def compute_qp_inequalities(self, configuration, dt):
        result = super().compute_qp_inequalities(configuration, dt)
        for i, (a, b) in enumerate(self.geom_id_pairs):
            distance = mujoco.mj_geomDistance(
                self.model,
                configuration.data,
                a,
                b,
                self.collision_detection_distance,
                None,
            )
            if distance < self.minimum_distance_from_collisions:
                result.h[i] = 0.2 * (distance - self.minimum_distance_from_collisions)
        return result
