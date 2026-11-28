"""Report excursions on the individual axes of each native arm and finger joint."""

from pathlib import Path
import sys
import numpy as np
from joints import Rig, read, write, geo, exp, logrot
from replan import euler, FINGERS, D


def evaluate(h, l):
    result = {}

    def record(j, seq, lo, hi, signs):
        angle = (
            euler(h.rest[j, :3, :3].T @ l[:, j, :3, :3], seq) / D * np.asarray(signs)
        )
        excess = np.maximum(np.asarray(lo) - angle, angle - np.asarray(hi))
        i, k = np.unravel_index(excess.argmax(), excess.shape)
        result[h.names[j]] = dict(
            sequence=seq,
            min_deg=angle.min(0).round(2).tolist(),
            max_deg=angle.max(0).round(2).tolist(),
            max_excess_deg=round(max(0, float(excess[i, k])), 3),
            worst_frame=int(i),
        )

    for s in "LR":
        side = 1 if s == "R" else -1
        record(h.idx(s + "_Hand"), "YXZ", [-45, -21, -41], [45, 21, 41], [1, 1, 1])
        record(h.idx(s + "_Forearm"), "XYZ", [3, -81, -0.1], [143, 81, 0.1], [1, 1, 1])
        record(
            h.idx(s + "_Clavicle"), "XZY", [-10, -24, -0.1], [38, 24, 0.1], [1, 1, 1]
        )
        for d in FINGERS:
            for i in (1, 2, 3):
                j = h.idx(s + "_" + d + str(i))
                if d == "Thumb" and i == 1:
                    record(j, "XYZ", [-55, -69, -55], [55, 69, 82], [1, side, side])
                elif i == 1:
                    record(j, "XYZ", [-20, -0.1, -4], [20, 0.1, 94], [1, 1, side])
                else:
                    record(
                        j,
                        "ZYX",
                        [-3, -0.1, -0.1],
                        [100 if i == 2 else 82, 0.1, 0.1],
                        [side, 1, 1],
                    )
    return result


if __name__ == "__main__":
    run = Path(sys.argv[1])
    root = run / "a1-joint-replan"
    h = Rig(run)
    for f in sorted((root / "final").glob("*/check.json")):
        ck = read(f)
        k = ck["key"]
        src = read(run / "a1-recorded-camera/tasks" / k / "input.json")
        a = evaluate(h, np.load(src["worker"])["local"])
        b = evaluate(h, np.load(f.with_name("worker.npz"))["local"])
        write(f.with_name("axes.json"), dict(worker=ck["sha256"], before=a, after=b))
        bad = [
            (n, v["max_excess_deg"]) for n, v in b.items() if v["max_excess_deg"] > 0.1
        ]
        if bad:
            print(k, bad, flush=True)
