"""Full-episode causal and release checks for hanging a cup on its rack."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dynamic_passive import simulate


def evaluate(probe, worker, variant, friction):
    z = dict(np.load(probe))
    r = simulate(z, variant=variant, mu=friction, record=True)
    xyz = r.pop("xyz")
    r.pop("rot")
    b, e = int(z["b"]), int(z["e"])
    source = z["T"][:, :3, 3]
    rise = (source[b:e, 2].max() - source[b, 2]) * 1000
    r.update(
        source_rise_mm=round(float(rise), 2),
        start_position_error_mm=round(
            float(np.linalg.norm(xyz[0] - source[0]) * 1000), 4
        ),
        hand=variant,
        friction=friction,
        worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest(),
        probe_sha256=hashlib.sha256(probe.read_bytes()).hexdigest(),
    )
    r["rack_release_passed"] = bool(
        any(k.startswith("rack_") for k in r["end_support_names"])
        and "table" not in r["end_support_names"]
        and not r["end_hand_contact"]
        and r["end_position_error_mm"] < 25
        and r["end_rotation_error_deg"] < 20
    )
    r["carry_passed"] = r.pop("passed")
    r["passed"] = (
        r["carry_passed"]
        and r["rack_release_passed"]
        and abs(r["object_rise_mm"] - rise) < 25
    )
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("probe", type=Path)
    p.add_argument("worker", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--variant", default="after")
    p.add_argument("--friction", default=0.65, type=float)
    a = p.parse_args()
    result = evaluate(a.probe, a.worker, a.variant, a.friction)
    a.output.write_text(json.dumps(result, indent=2))
    print(result)
