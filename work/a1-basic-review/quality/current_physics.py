from dynamic_passive import *
import hashlib

if __name__ == "__main__":
    dr = Path(sys.argv[1])
    z = dict(np.load(dr / "physics/probe.npz"))
    r = simulate(z)
    c = simulate(z, variant="no_hand")
    digest = hashlib.sha256((dr / "worker.npz").read_bytes()).hexdigest()
    target_support = r["end_on_support"]
    if (
        dr.name == "hang_the_cup_on_rack_left_arm"
        or dr.name == "hang_the_cup_on_rack_right_arm"
    ):
        target_support = any(k.startswith("rack_") for k in r["end_support_names"])
        target_support &= "table" not in r["end_support_names"]
        target_support &= not r["end_hand_contact"]
        target_support &= (
            r["end_position_error_mm"] < 25 and r["end_rotation_error_deg"] < 20
        )
    report = {
        "worker_sha256": digest,
        "passed": bool(r["passed"] and not c["passed"] and target_support),
        "worker": r,
        "without_hand": c,
        "mujoco_version": mj.__version__,
        "reference_lift_mm": float(
            (z["T"][int(z["b"]) : int(z["e"]), 2, 3].max() - z["T"][int(z["b"]), 2, 3])
            * 1000
        ),
        "actuation": "force-limited dynamic hand proxies only",
    }
    (dr / "passive_dynamics-verdict.json").write_text(json.dumps(report, indent=2))
    print(report)
