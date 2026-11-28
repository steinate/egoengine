"""Test small wrist-path corrections against the same unactuated object before arm IK."""

import sys, json, itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.interpolate import PchipInterpolator
from passive import run


def offset(task, T, b, e, choice):
    a, up, lateral, depth = choice
    times = np.arange(len(T))
    xp = [0, max(1, b - 58), b - 28, b - 10, b + 2, e - 1, min(len(T) + 40, e + 36)]
    if task == "drawer":
        vectors = [
            [0, 0, 0],
            [0, 0, 0],
            [a, 0, up],
            [a * 0.65, 0, up * 0.85],
            [lateral, 0, depth],
            [lateral, 0, depth],
            [0, 0, 0],
        ]
    else:
        vectors = [
            [0, 0, 0],
            [0, 0, 0],
            [a, up, 0],
            [a * 0.65, up, 0],
            [lateral, depth, 0],
            [lateral, depth, 0],
            [0, 0, 0],
        ]
    local = PchipInterpolator(xp, np.array(vectors) / 1000)(times)
    return np.einsum("tij,tj->ti", T[:, :3, :3], local)


def init(folder):
    global p, z, task
    p = Path(folder)
    z = dict(np.load(p / "probe.npz"))
    task = p.name


def evaluate(choice):
    dz = offset(task, z["T"], int(z["b"]), int(z["e"]), choice)
    trial = {k: (v + dz if k.startswith("after_pos_") else v) for k, v in z.items()}
    r = run(task, trial, "after", 0.65)
    if task == "drawer":
        score = (
            r["rmse"]
            + abs(r["achieved"] - r["requested"]) * 0.45
            + max(0, r["normal_force_peak_N"] - 25) * 0.18
        )
    else:
        err = np.array(r["carry_err_mm"])[int(z["b"]) : int(z["e"])]
        score = (
            0.8 * err.mean()
            + 0.3 * np.quantile(err, 0.95)
            + 0.4 * (1 - r["contact_fraction"]) * 40
            + max(0, r["normal_force_peak_N"] - 30) * 0.12
            - 0.12 * min(185, r["object_rise_mm"])
        )
    return dict(
        choice=choice,
        score=score,
        stats={k: v for k, v in r.items() if not isinstance(v, list)},
    )


if __name__ == "__main__":
    p = Path(sys.argv[1])
    t = p.name
    rng = np.random.default_rng(138)
    grid = (
        [[-25, 20], [10, 65], [-18, 18], [-16, 10]]
        if t == "drawer"
        else [[-45, 5], [-17, 25], [-22, 28], [-18, 12]]
    )
    choices = [[0] * 4] + [
        np.rint([rng.uniform(*bounds) for bounds in grid]).astype(int).tolist()
        for _ in range(int(sys.argv[2]))
    ]
    if len(sys.argv) > 3:
        center = np.array(json.loads(sys.argv[3]))
        span = np.array([15, 14, 14, 12])
        choices = [center.tolist()] + [
            np.rint(center + rng.uniform(-span, span)).astype(int).tolist()
            for _ in range(int(sys.argv[2]))
        ]
    with ProcessPoolExecutor(4, initializer=init, initargs=(str(p),)) as ex:
        rows = sorted(ex.map(evaluate, choices), key=lambda r: r["score"])
    (p / "search.json").write_text(json.dumps(rows, indent=2))
    print(rows[:2], flush=True)
