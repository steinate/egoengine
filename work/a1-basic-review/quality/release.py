"""Fail closed before any review videos can be promoted to the public review folder."""

from quality import *
from fit import events, interval
import hashlib


def provenance(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def body(h, local, w):
    g = local.copy()
    for j, p in enumerate(h.parents):
        g[:, j] = (w if p < 0 else g[:, p]) @ local[:, j]
    pos = lambda name: g[:, h.idx(name), :3, 3]
    trunk = pos("NeckTwist01") - pos("Hip")
    vert = np.array([0.0, 0.0, 1.0])
    tilt = np.rad2deg(
        np.arccos(np.clip(trunk @ vert / np.linalg.norm(trunk, axis=1), -1, 1))
    )
    arm = [
        i
        for i, s in enumerate(h.names)
        if any("/" + side + "_Clavicle" in s for side in "LR")
    ]
    ids = [i for i in range(len(h.names)) if i not in arm]
    # Absolute rest-relative angles for the complete hip, spine, head and leg chains.
    out = {}
    delta = h.rest[ids, :3, :3].transpose(0, 2, 1) @ local[0, ids, :3, :3]
    angles = Rotation.from_matrix(delta).magnitude() * 180 / np.pi
    for j, v in zip(ids, angles):
        out[h.short[j]] = round(float(v), 3)
    return dict(
        max_torso_tilt_deg=round(float(tilt.max()), 2),
        max_stationary_joint_change=float(abs(local[:, ids] - local[0:1, ids]).max()),
        stationary_rest_angle_deg=out,
    )


def assess(h, key):
    dr = HERE / key
    info = read(LAYOUT / key / "fit.json")
    data = np.load(dr / "worker.npz")
    t = read(dr / "candidate-audit.json")
    c = read(dr / "contacts.json")
    stationary = body(h, data["local"], data["world_transform"])
    original = np.load(LAYOUT / key / "worker.npz")
    b = stationary["stationary_rest_angle_deg"]
    limits = {
        "Hip": 20,
        "Spine01": 25,
        "Spine02": 25,
        "Waist": 25,
        "NeckTwist01": 40,
        "NeckTwist02": 40,
        "Head": 45,
    }
    fixed_fail = [name for name, cap in limits.items() if name in b and b[name] > cap]
    for s in "LR":
        for bone, cap in [("Thigh", 65), ("Calf", 100), ("Foot", 40), ("ToeBase", 50)]:
            name = s + "_" + bone
            if name in b and b[name] > cap:
                fixed_fail.append(name)
    gates = dict(
        same_scene_time_camera=c["source_invariants"]
        and all(
            np.array_equal(original[n], data[n])
            for n in ("source_frame", "time", "ego", "front", "world_transform")
        ),
        initial_table_clearance=all(t[s]["opening_clearance_mm"] >= 8 for s in "LR"),
        full_table_clearance=all(t[s]["worst_table_mm"] >= -2 for s in "LR"),
        arm_finger_limits=all(
            max(t[s]["arm_manifold_error_deg"], t[s]["finger_manifold_error_deg"]) <= 1
            for s in "LR"
        ),
        stationary_body_limits=not fixed_fail
        and stationary["max_torso_tilt_deg"] <= 5
        and stationary["max_stationary_joint_change"] < 1e-5,
        angular_continuity=all(
            c[s]["max_joint_step_deg"] <= 12 and c[s]["max_joint_step_change_deg"] <= 4
            for s in "LR"
        ),
        recorded_rigid_geometry=c["geometry_complete"],
    )
    exact_file = dr / "exact-contact.json"
    exact = read(exact_file) if exact_file.exists() else {}
    gates["native_opening_geometry"] = bool(exact.get("opening_passed"))
    if info["kind"] != "cloth":
        gates["no_confirmed_deep_mesh_witness"] = (
            "deep_witnesses" in exact and not exact["deep_witnesses"]
        )
    modes = {}
    if info["kind"] == "cloth":
        cl = read(dr / "cloth-contact.json")
        gates["material_pinch"] = all(
            x["opposed_material_fraction"] >= 0.95 for s in "LR" for x in cl[s]["holds"]
        )
        # Vertex distances indicate proximity only; a complete swept shell test is separate.
        cross = dr / "cloth-crossing.json"
        gates["cloth_edge_intersection"] = cross.exists() and read(cross).get(
            "passed", False
        )
    else:
        clear = full = True
        opp = True
        for s in "LR":
            active = {x["object"] for x in events(info, s) if interval(x)[0] == 0}
            for k, o in c[s]["objects"].items():
                clear &= o["opening_mm"] >= (-2 if k in active else 8)
                full &= o["min_mm"] >= -2
            for x in c[s]["holds"]:
                parallel = any(
                    o["object"] == x["object"]
                    and min(x["end"], o["end"]) - max(x["begin"], o["begin"]) > 10
                    for o in c["R" if s == "L" else "L"]["holds"]
                )
                mode = (
                    "bimanual support"
                    if parallel
                    else (
                        "held torque"
                        if key.startswith(("pour_", "watering_"))
                        else "grasp"
                    )
                )
                modes[x["object"]] = mode
                if mode == "bimanual support":
                    balance = dr / "bimanual-support.json"
                    gates["joint_load_distribution"] = (
                        balance.exists()
                        and read(balance).get("worker_sha256")
                        == provenance(dr / "worker.npz")
                        and read(balance).get("passed", False)
                    )
                else:
                    opp &= x["bilateral_patch_fraction"] >= 0.95
        gates.update(
            opening_object_clearance=clear,
            full_object_clearance=full,
            opposed_skin_patches=opp,
        )
    # A dynamic or visual report must refer to the exact selected Worker animation.
    sha = provenance(dr / "worker.npz")
    for k in ["self_collision", "passive_dynamics", "visual_review"]:
        p = dr / (k + "-verdict.json")
        rec = read(p) if p.exists() else {}
        gates[k] = bool(rec.get("passed") and rec.get("worker_sha256") == sha)
    ck = read(dr / "checked.json") if (dr / "checked.json").is_file() else {}
    video = dr / "pair.mp4"
    reviewed = rec.get("pair_sha256")
    gates["reviewed_encoding"] = bool(
        video.is_file()
        and ck.get("inputs", {}).get("worker.npz") == sha
        and ck.get("inputs", {}).get("motion.npz")
        == provenance(LAYOUT / key / "motion.npz")
        and reviewed == ck.get("pair_sha256")
        and reviewed == provenance(video)
    )
    return dict(
        reviewed_pair_sha256=reviewed,
        key=key,
        frames=len(data["local"]),
        worker_sha256=sha,
        source_motion_sha256=provenance(LAYOUT / key / "motion.npz"),
        stationary_body=stationary,
        joint_limit_violations=fixed_fail,
        contact_modes=modes,
        gates=gates,
        approved=all(gates.values()),
    )


if __name__ == "__main__":
    h = Human()
    rows = []
    for r in read(LAYOUT / "tasks.json"):
        row = assess(h, r["key"])
        rows.append(row)
        write(HERE / r["key"] / "release.json", row)
    write(HERE / "release-manifest.json", rows)
    print(
        {
            k: sum(r["gates"].get(k, False) for r in rows)
            for k in sorted({k for r in rows for k in r["gates"]})
        }
    )
    print("approved", sum(r["approved"] for r in rows))
