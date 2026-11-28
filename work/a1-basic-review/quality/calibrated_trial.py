"""Run the entire native Worker IK and geometry checks on the independently corrected support."""

import quality, fit, batch, contacts, stabilize, table_edge, pinch_probe, exact
from quality import *
import shutil

if __name__ == "__main__":
    key = "insert_the_flower_in_vase_left_arm"
    base = HERE
    cal = base / "support-fit"
    root = base / "support-retest"
    dr = root / key
    dr.mkdir(exist_ok=True, parents=True)
    if not (dr / "objects").exists():
        (dr / "objects").symlink_to(base / key / "objects")
    for m in [quality, fit, batch, contacts, stabilize, table_edge, pinch_probe, exact]:
        m.HERE = root
        m.LAYOUT = cal
    h = Human()
    fit.solve(h, key, 220, 3)
    stabilize.run(h, key)
    table_edge.repair(h, key)
    contacts.verify(h, key)
    exact.run(h, key)
    pinch_probe.run(h, key, "flower")
