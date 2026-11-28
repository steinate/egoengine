"""Replay a complete motor-free mechanism with finite hand forces and a no-hand control."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dynamic_passive import simulate


def check(task, probe, out, fixture):
    z = dict(np.load(probe))
    if fixture is not None:
        z.update(dict(np.load(fixture)))
    rows = []
    for variant, friction in [
        ("no_hand", 0.65),
        ("after", 0.65),
        ("after", 0.45),
        ("after", 0.8),
    ]:
        r = simulate(z, variant=variant, mu=friction, mechanism=task)
        rows.append(
            {
                k: r[k]
                for k in [
                    "passed",
                    "achieved",
                    "requested",
                    "rmse",
                    "unit",
                    "peak_normal_per_contact_N",
                    "contact_fraction",
                    "moving_contact_fraction",
                    "first_force_frame",
                    "first_moving_frame",
                    "moving_frames",
                ]
            }
        )
        rows[-1].update(hand=variant, friction=friction)
    passed = (
        fixture is not None
        and abs(rows[0]["achieved"]) < 1
        and all(
            r["passed"]
            and r["moving_contact_fraction"] >= 0.95
            and r["first_force_frame"] is not None
            and r["first_force_frame"] <= r["first_moving_frame"]
            for r in rows[1:]
        )
    )
    out.write_text(
        json.dumps(
            dict(passed=passed, includes_fixture=fixture is not None, trials=rows,
                 probe_sha256=hashlib.sha256(probe.read_bytes()).hexdigest(),
                 worker_sha256=hashlib.sha256((probe.parent/"worker.npz").read_bytes()).hexdigest() if (probe.parent/"worker.npz").exists() else None,
                 fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest() if fixture else None),
            indent=2,
        )
    )
    print(task, rows, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["drawer", "knob"])
    p.add_argument("probe", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fixture", type=Path)
    check(**vars(p.parse_args()))
