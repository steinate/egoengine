"""Record the exact parent motions and calibrations used for each fitted trajectory."""

from common import *


def invocation(k, r):
    v = r["variant"]
    parent = r.get("parent_trial")
    if parent is None:
        return ["solve_family.py", k, v]
    if v in ("C", "G", "H", "L", "M", "N") or v.startswith("shell"):
        return ["clear_skin.py", k, parent, v]
    if v in ("I", "J") or v.startswith("rigid"):
        return ["transport.py", k, parent, v, str(r["anchor_rank"])]
    if v in ("K", "S"):
        return ["finish_motion.py", k, parent, v, str(r["smoothing_strength"])]
    if v == "P":
        return ["idle.py", k, parent, v]
    if v == "W":
        return ["wrist_rate.py", k, parent, v]
    if v in ("Y", "flank", "mid1", "mid2"):
        return ["slide_patch.py", k, parent, v, *map(str, r["surface_slide"])]
    if v.startswith("slide-"):
        return ["continuous_grip.py", k, parent, r["second_trial"], v]
    if v.startswith("curl"):
        return ["digit_clearance.py", k, parent, v]
    if v in ("Q", "T", "U", "V", "Z", "Z2") or v.startswith("grip"):
        return ["clearance_path.py", k, parent, v, str(r["clearance_scale"])]
    raise ValueError(v)


def snapshot(k):
    dr = ROOT / "final" / k
    recipe = read(dr / "recipe.json")
    seed = REG / k / "worker.npz"
    steps = []
    seen = set()

    def visit(r):
        v = r["variant"]
        if v in seen:
            return
        for field, hash_field in [
            ("parent_trial", "parent_sha256"),
            ("second_trial", "second_sha256"),
        ]:
            if field not in r:
                continue
            path = ROOT / "trials" / r[field] / k
            assert digest(path / "worker.npz") == r[hash_field]
            visit(read(path / "recipe.json"))
        seen.add(v)
        motion = ROOT / "trials" / v / k / "worker.npz"
        steps.append(
            dict(parameters=r, argv=invocation(k, r), worker_sha256=digest(motion))
        )

    visit(recipe)
    write(dr / "lineage.json", dict(seed_sha256=digest(seed), steps=steps))


if __name__ == "__main__":
    for p in sorted((ROOT / "final").glob("*/recipe.json")):
        snapshot(p.parent.name)
