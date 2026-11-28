from common import *
from features import slices, cross


def alternate(k, p, tri, variant):
    p = dict(p)
    goal = np.array(p["surface_targets"])
    W, t, H = p["mesh_size"]
    kind = p["kind"]
    if kind == "rim":
        height = [0.004, 0.005, 0.008] if variant == "D" else [0.0025, 0.004, 0.006]
        xs = goal[:, 0].copy()
        if k == "open_the_microwave_right_arm":
            # The broad door is already ajar. Use an upper rim patch at least 6 cm from the hinge.
            xs = np.array([0.064, 0.061, 0.071])
        if k == "open_the_microwave_left_arm":
            xs += np.minimum(0.025, W - 0.015 - xs.max())
        for j, (x, gap) in enumerate(zip(xs, height)):
            z = H - gap
            v = cross(slices(tri, z), x)
            goal[j] = [x, v.max() + 0.0013 if j == 0 else v.min() - 0.0013, z]
    elif kind == "handle":
        # Thumb and curling fingertips approach opposite quadrants of the actual bar cross-section.
        angle = (56 if variant == "D" else -62) * np.pi / 180
        front = np.array([np.sin(angle), np.cos(angle)])
        tangent = np.array([front[1], -front[0]])
        axes = np.stack([tangent, front], 1)
        normals = []
        for j, pt in enumerate(goal):
            z = pt[2]
            segment = slices(tri, z)
            rod = segment[segment[:, :, 1].min(1) > t * 0.5]
            mid = (rod[:, :, :2].min((0, 1)) + rod[:, :, :2].max((0, 1))) / 2
            uv = (rod[:, :, :2] - mid) @ axes
            xx = 0.00015
            v = cross(np.dstack([uv, np.zeros(uv.shape[:2])]), xx)
            sign = 1 if j == 0 else -1
            pos = (
                mid
                + np.array([xx, (v.max() if j == 0 else v.min()) + sign * 0.0012])
                @ axes.T
            )
            goal[j] = [*pos, z]
            normals.append([*list(sign * front), 0])
        p["outward_normals"] = normals
    p.update(surface_targets=goal.tolist(), patch_variant=variant)
    return p
