from pathlib import Path
from passive import run
import json, sys, numpy as np

folder = Path(sys.argv[1])
task = folder.name
cam = np.array(json.load(open(sys.argv[2]))[sys.argv[3]])
expected = next(
    r
    for r in json.load(open(folder / "passive.json"))
    if r["variant"] == "after" and r["scope"] == "full" and r["friction"] == 0.65
)
actual = run(
    task,
    dict(np.load(folder / "probe.npz")),
    "after",
    0.65,
    record=folder / "unpowered.mp4",
    camera=cam,
)
assert np.allclose(actual["trace"], expected["trace"], atol=1e-5)
