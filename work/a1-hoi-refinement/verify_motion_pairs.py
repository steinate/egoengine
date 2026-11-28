"""Compare the selected Worker animation and the previous one at identical episode frames."""

import json
import sys
from pathlib import Path

import numpy as np


def verify(directory, picks):
    rows = {}
    for task, version in picks.items():
        chosen = directory / f"{task}-{version}"
        baseline = json.loads((chosen / "motion.json").read_text())["previous"]
        previous = directory / f"{task}-{baseline}"
        with np.load(previous / "worker.npz") as old, np.load(
            chosen / "worker.npz"
        ) as new:
            checks = {
                name: np.array_equal(old[name], new[name])
                for name in ("time", "source_frame", "ego", "front", "world_transform")
            }
            if not all(checks.values()):
                raise ValueError(f"{task} differs in {checks}")
            row = {"frames": len(new["time"]), "identical_arrays": checks}
            if task == "open_the_laptop":
                from continuous import Hand, Human, coordinates

                opening = json.loads((chosen / "edge-check.json").read_text())
                end = opening["first_one_degree_open_frame"]
                measures = {}
                for label, data in (("previous", old), ("new", new)):
                    worker = Hand(Human(), "R", data["local"], data["world_transform"])
                    index = coordinates(worker, worker.local)[:, 1]
                    measures[label] = {
                        str(stop): float(np.ptp(index[:stop, 2]) * 1000)
                        for stop in (51, end)
                    }
                row["index_z_range_mm_for_frames_before_exclusive_end"] = measures
            rows[task] = row
    return rows


if __name__ == "__main__":
    print(
        json.dumps(
            verify(Path(__file__).resolve().parent, json.load(sys.stdin)), indent=2
        )
    )
