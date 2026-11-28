"""Keep the bounded trajectories and the independent reasons for withholding their clips."""

from pathlib import Path
import sys, shutil, numpy as np
from joints import Rig, read, write
from settle import settle
from check_handle import inspect
from joint_axes import evaluate
from shoulder import humeral
from remedy_batch import promote


def finalize(run):
    root = run / "a1-joint-replan"
    h = Rig(run)
    k = "watering_plants_right_arm"
    p = root / "wrap_settled/final" / k
    settle(run, root, k, "wrap", "wrap_settled")
    if (p / "worker.npz").exists():
        shutil.copyfile(root / "wrap/final" / k / "targets.npz", p / "targets.npz")
        inspect(run, "wrap_settled")
        report = read(p / "handle-check.json")
        v = read(p / "verify.json")
        l = np.load(p / "worker.npz")["local"]
        if (
            "world wrist motion" not in v["reasons"]
            and "joint envelope" not in v["reasons"]
            and max(abs(humeral(h, l, s)).max() for s in "LR") <= 90.02
            and max(x["max_excess_deg"] for x in evaluate(h, l).values()) <= 0.1
        ):
            if report["replanned"]["opposed_fraction"] < 0.97:
                v["reasons"].append("opposed grasp duration")
            if report["replanned"]["peak_penetration_mm"] > 3:
                v["reasons"].append("solid penetration")
            v["handle_validation"] = report
            write(p / "verify.json", v)
            promote(p, root / "final" / k)
    k = "sort_the_table_waste"
    p = root / "precision/final" / k
    l = np.load(p / "worker.npz")["local"]
    v = read(p / "verify.json")
    spec = read(p / "opposition.json")
    if (
        read(p / "check.json")["limits_ok"]
        and "world wrist motion" not in v["reasons"]
        and max(abs(humeral(h, l, s)).max() for s in "LR") <= 90.02
        and max(x["max_excess_deg"] for x in evaluate(h, l).values()) <= 0.1
    ):
        v["can_validation"] = spec
        if any(x["fraction"] < 0.97 for x in spec):
            v["reasons"].append("opposed grasp duration")
        if any(x["max_penetration_mm"] > 3 for x in spec):
            v["reasons"].append("solid penetration")
        write(p / "verify.json", v)
        promote(p, root / "final" / k)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    sys.path.insert(0, str(run / "a1-hoi-quality"))
    finalize(run)
