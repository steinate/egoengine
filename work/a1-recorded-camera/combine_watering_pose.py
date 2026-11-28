"""Combine a refitted operating arm with an unobstructed resting arm on the same episode."""

import argparse
from pathlib import Path
import sys
import numpy as np


def combine(run, rest, grasp, output):
    sys.path.insert(0, str(run / "a1-hoi-quality"))
    from quality import Human

    with np.load(rest) as source, np.load(grasp) as fitted:
        for field in ("world_transform", "source_frame"):
            if field in source or field in fitted:
                np.testing.assert_array_equal(source[field], fitted[field])
        d = dict(source)
        if d["local"].shape != fitted["local"].shape:
            raise ValueError("Worker frame or joint counts differ")
        h = Human()
        names = ["Clavicle", "Upperarm", "Forearm", "Hand"] + [
            digit + str(j) for digit in h.fingers for j in (1, 2, 3)
        ]
        ids = [h.idx("L_" + name) for name in names]
        d["local"][:, ids, :3, :3] = fitted["local"][:, ids, :3, :3]
    np.savez_compressed(output, **d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "rest", "grasp", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    combine(a.run, a.rest, a.grasp, a.output)
