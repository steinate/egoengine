"""Evaluate registered grasp candidates with a free object, native skin and gravity."""

from pathlib import Path
import argparse, json
import numpy as np
from dynamic_passive import simulate


def evaluate(path, kind, mu):
    z = dict(np.load(path))
    hand = "no_hand" if kind == "none" else "after"
    result = simulate(z, variant=hand, mu=mu)
    b, e = int(z["b"]), int(z["e"])
    rise = float(np.ptp(z["T"][b:e, 2, 3]) * 1000)
    target = float((z["T"][b:e, 2, 3].max() - z["T"][b, 2, 3]) * 1000)
    task = next(
        (
            p.name
            for p in path.parents
            if p.name.startswith(("hang_the_cup_on_rack_", "pour_Baijiu_"))
        ),
        None,
    )
    if task is None:
        raise ValueError(
            "A registered task directory is required to judge final support"
        )
    supported = (
        (
            any(x.startswith("rack_") for x in result["end_support_names"])
            and "table" not in result["end_support_names"]
        )
        if task.startswith("hang_the_cup_on_rack_")
        else "table" in result["end_support_names"]
    )
    result.update(
        carry_passed=result["passed"],
        source_rise_mm=target,
        motion_range_z_mm=rise,
        mu=mu,
        hand=kind,
    )
    result["passed"] = bool(
        result["carry_passed"]
        and supported
        and not result["end_hand_contact"]
        and result["end_position_error_mm"] < 25
        and result["end_rotation_error_deg"] < 20
        and abs(result["object_rise_mm"] - target) < 25
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("probe", type=Path)
    parser.add_argument("kind", choices=["candidate", "baseline", "none"])
    parser.add_argument("--mu", type=float, default=0.65)
    c = parser.parse_args()
    r = evaluate(c.probe, c.kind, c.mu)
    dest = c.probe.parent / f"{c.kind}-mu{c.mu:.2f}.json"
    dest.write_text(json.dumps(r, indent=2))
    print(c.probe.parent.name, c.kind, r, flush=True)
