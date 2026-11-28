"""Choose graspable surface patches on the active object of a recorded contact."""

import numpy as np
from scipy.spatial import cKDTree
from affordance import choose_targets, surface_samples, unit


def contact_intent(task, obj):
    family = task.removesuffix("_left_arm").removesuffix("_right_arm")
    targets = {
        ("insert_the_flower_in_vase", "oo3d_object1"): "stem",
        ("insert_the_markpen_in_penholder", "oo3d_object1"): "shaft",
        ("organize_the_brushes", "brush_pen"): "shaft",
        ("arrange_the_tableware", "fork"): "utensil_grip",
        ("arrange_the_tableware", "knife"): "utensil_grip",
        ("hang_the_cup_on_rack", "oo3d_object1"): "cup_handle",
        ("watering_plants", "watering_can"): "jug_handle",
        ("pour_water", "pot"): "jug_handle",
        ("pour_redwine", "decanter"): "bottle_body",
        ("pour_Baijiu", "liquors"): "bottle_body",
    }
    if task.startswith("store_the_toothbrushes_part") and obj in (
        "tooth_brush",
        "tooth_paste",
    ):
        return "brush_or_tube"
    if family == "organize_the_glues_language" and obj in ("base0", "base1", "base2"):
        return "glue_body"
    if family in ("organize_colorful_cups", "organize_the_colorful_cups") and obj in (
        "cup_pink",
        "cup_purple",
    ):
        return "cup"
    return targets.get((family, obj))


def shaft_targets(x, normals, pads, intent):
    """Find a contiguous narrow section near the demonstrated contact, excluding both ends."""
    origin = x.mean(0)
    axis = np.linalg.svd(x - origin, full_matrices=False)[2][0]
    t = (x - origin) @ axis
    lo, hi = np.quantile(t, [0.002, 0.998])
    length = hi - lo
    hint = pads[:2].mean(0)
    transverse = unit(np.cross(axis, np.eye(3)[np.argmin(abs(axis))]))
    plane = np.column_stack((transverse, np.cross(axis, transverse)))
    slice_size = np.clip(0.07 * length, 0.004, 0.012)
    choices = []
    for center in np.linspace(lo + 0.19 * length, hi - 0.19 * length, 27):
        near = abs(t - center) < slice_size
        if near.sum() < 22:
            continue
        uv = (x[near] - origin) @ plane
        low, high = np.quantile(uv, [0.04, 0.96], axis=0)
        widths = high - low
        if (
            widths.max()
            > (0.014 if intent == "stem" else 0.052 if intent == "tube" else 0.031)
            or widths.min() < 0.0008
        ):
            continue
        mid = origin + axis * center + plane @ ((low + high) / 2)
        # The semantic contact record disambiguates the grip end of a knife or fork.
        cost = (
            np.linalg.norm(mid - hint)
            + (0.85 if intent == "stem" else 0.2) * widths.max()
        )
        choices.append((cost, center, mid, widths))
    if not choices:
        raise ValueError("No reachable narrow shaft section in this mesh")
    _, center, mid, widths = min(choices, key=lambda choice: choice[0])
    direction = pads[0] - pads[1]
    direction -= axis * (direction @ axis)
    direction = unit(direction) if np.linalg.norm(direction) > 1e-6 else transverse
    along = np.sign((pads[2] - pads[1]) @ axis) or 1
    digits = [0, 1, 2]
    targets = []
    ns = []
    for radial, offset in [
        (direction, 0.0),
        (-direction, -along * 0.003),
        (-direction, along * min(0.012, 0.08 * length)),
    ]:
        side = x - mid - np.outer(t - center, axis)
        facing = np.einsum("ij,j->i", side, radial)
        eligible = (
            (abs(t - center - offset) < slice_size)
            & (facing > 0)
            & (abs(normals @ axis) < 0.78)
        )
        if not eligible.any():
            raise ValueError("No lateral pad contact on shaft")
        ideal = mid + axis * offset + radial * 0.5 * max(widths)
        k = np.argmin(np.where(eligible, np.linalg.norm(x - ideal, axis=1), np.inf))
        targets.append(x[k])
        ns.append(normals[k] if normals[k] @ radial > 0 else -normals[k])
    return np.stack(targets), np.stack(ns), digits


def projecting_handle(x, normals, up, pads):
    """Find opposing patches on a solid grip protruding on the demonstrated side."""
    z = x @ up
    lo, hi = np.quantile(z, [0.003, 0.997])
    body = (z > lo + 0.15 * (hi - lo)) & (z < lo + 0.43 * (hi - lo))
    core = np.median(x[body], axis=0)
    hint = pads[:2].mean(axis=0)
    radial = hint - core
    radial = unit(radial - up * (radial @ up))
    if np.linalg.norm(radial) < 0.95:
        raise ValueError("Ambiguous handle side")
    depth = unit(np.cross(up, radial))
    reach = (x - core) @ radial
    barrel = np.quantile(reach[body], 0.97)
    outer = np.quantile(reach, 0.999)
    if outer - barrel < 0.016:
        raise ValueError("No protruding grip beyond body wall")
    candidates = []
    for r in np.linspace(barrel + 0.007, outer - 0.006, 20):
        band = (abs(reach - r) < 0.005) & (z > lo + 0.35 * (hi - lo))
        if band.sum() < 30:
            continue
        points = x[band]
        width = np.ptp(np.quantile(points @ depth, [0.03, 0.97]))
        height = np.ptp(np.quantile(points @ up, [0.03, 0.97]))
        if not (0.004 < width < 0.048 and 0.003 < height < 0.058):
            continue
        mid = np.median(points, axis=0)
        candidates.append((np.linalg.norm(mid - hint), r, mid, width, height))
    if not candidates:
        raise ValueError("No graspable solid handle cross-section")
    _, r, mid, width, height = min(candidates, key=lambda item: item[0])
    # Prefer the opposed face orientation closest to the original thumb approach.
    diff = pads[0] - pads[1]
    face_axis, diam = (
        (depth, width) if abs(diff @ depth) > abs(diff @ up) else (up, height)
    )
    facing = face_axis * (1 if diff @ face_axis >= 0 else -1)
    targets = []
    ns = []
    for sign, shift in [(1, 0.0), (-1, 0.003), (-1, -0.006)]:
        allowed = (reach > barrel + 0.004) & (abs(reach - r - shift) < 0.008)
        allowed &= ((x - mid) @ (sign * facing) > 0.2 * diam) & (
            abs(normals @ facing) > 0.55
        )
        if not allowed.any():
            raise ValueError("Missing opposed solid handle surface")
        goal = mid + sign * facing * 0.5 * diam + shift * radial
        k = np.argmin(np.where(allowed, np.linalg.norm(x - goal, axis=1), np.inf))
        targets.append(x[k])
        ns.append(normals[k] * np.sign(normals[k] @ (sign * facing)))
    return np.array(targets), np.array(ns), [0, 1, 2], "solid_handle"


def select_surface(task, obj, tri, up, pads):
    intent = contact_intent(task, obj)
    if intent is None:
        return None
    x, n = surface_samples(tri, 65000)
    up = unit(up)
    if intent == "brush_or_tube":
        centered = x - x.mean(0)
        axes = np.linalg.svd(centered, full_matrices=False)[2]
        dims = np.ptp(np.quantile(centered @ axes.T, [0.005, 0.995], axis=0), axis=0)
        intent = "shaft" if dims[0] > 6 * dims[1] else "tube"
    if intent == "tube":
        pts, normal, digits = shaft_targets(x, n, pads, "tube")
        return pts, normal, digits, "tube_tripod"
    if intent in ("shaft", "stem", "utensil_grip"):
        pts, normal, digits = shaft_targets(x, n, pads, intent)
        return pts, normal, digits, intent
    kind = "pour_bottle" if intent in ("bottle_body", "glue_body") else "carry_cup"
    pts, digits, info = choose_targets(tri, up, pads, kind)
    if intent in ("cup_handle", "jug_handle") and info["family"] != "handle":
        return projecting_handle(x, n, up, pads)
    if intent == "jug_handle":
        # A spout can also have an opening. Only accept the handle on the recorded grip side.
        center = np.median(x, axis=0)
        v = pts.mean(0) - center
        w = pads[:2].mean(0) - center
        v -= up * (up @ v)
        w -= up * (up @ w)
        if v @ w <= 0:
            return projecting_handle(x, n, up, pads)
    if (
        info["family"] == "body_wrap"
        and np.linalg.norm(pts[0] - pts[1:], axis=1).max() > 0.105
    ):
        # Wide-bellied decanters have a narrower load-bearing shoulder. Use a
        # measured band below the rim, sized to the thumb-to-finger span.
        z = x @ up
        low, high = np.quantile(z, [0.005, 0.995])
        center = np.median(x, axis=0)
        candidates = []
        for height in np.linspace(
            low + 0.4 * (high - low), low + 0.84 * (high - low), 24
        ):
            band = abs(z - height) < 0.009
            if band.sum() < 35:
                continue
            offset = x[band] - np.median(x[band], axis=0)
            diameter = 2 * np.quantile(
                np.linalg.norm(offset - np.outer(offset @ up, up), axis=1), 0.85
            )
            if 0.032 < diameter < 0.082:
                candidates.append((abs(diameter - 0.065), height))
        if not candidates:
            raise ValueError("No reachable wrap band")
        height = min(candidates)[1]
        new = []
        for anchor, dz in zip(pts, [0.003, 0.014, 0.004, -0.006, -0.016]):
            az = anchor - center
            az = unit(az - up * (az @ up))
            band = abs(z - height - dz) < 0.004
            if not band.any():
                raise ValueError("Missing support band")
            new.append(x[np.argmax(np.where(band, (x - center) @ az, -np.inf))])
        pts = np.asarray(new)
        info = {"family": "shoulder_wrap"}
    nearest = cKDTree(x).query(pts)[1]
    return pts, n[nearest], digits, info["family"]
