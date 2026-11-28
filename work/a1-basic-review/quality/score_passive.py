"""Run the existing passive rig in independent local processes."""

import json, sys, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "a1-hoi-refinement/three-task")
)
if not (Path(sys.path[0]) / "passive.py").exists():
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[1] / "a1-hoi-refinement/three-task")
    )
from passive import run


def trial(p):
    z = dict(np.load(p))
    row = run("cup", z, "after", 0.65, os.getenv("TEST_STAGE", "full"))
    fields = (
        "passed",
        "object_rise_mm",
        "max_carry_error_mm",
        "contact_fraction",
        "max_carry_rotation_deg",
        "end_on_support",
        "end_hand_contact",
    )
    return {"id": p.stem, **{k: row[k] for k in fields}}


if __name__ == "__main__":
    dr = Path(sys.argv[1])
    rows = []
    with ProcessPoolExecutor(max_workers=5) as pool:
        for r in pool.map(trial, sorted(dr.glob("*.npz"))):
            rows.append(r)
            print(r, flush=True)
    (dr / (os.getenv("TEST_STAGE", "full") + "-results.json")).write_text(
        json.dumps(rows, indent=2)
    )
