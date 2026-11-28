from pathlib import Path
import sys, json, os
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RUN = BASE.parent
sys.path.insert(0, str(BASE))
from solve_hoi import Hand, Human, tensor, geometry, inputs, load_skin
from track import loadcache

TASKS = {
    "drawer": ("pull_the_storagefurniture_left_arm_bottom", "continuous"),
    "knob": ("rotate_the_left_hearth_right_arm_clockwise", "clear-motion"),
    "cup": ("cup", "balanced"),
}


def paths(task):
    key, version = TASKS[task]
    src = (BASE if task != "cup" else RUN / "a1-worker-contact") / (key + "-" + version)
    return src, HERE / (task + os.getenv("HOI_TRIAL", ""))


def load(task):
    old, out = paths(task)
    out.mkdir(exist_ok=True)
    info = json.loads((old / "retarget.json").read_text())
    data = dict(np.load(old / "worker.npz"))
    c = info["contacts"][0]
    if task == "cup":
        p = RUN / "a1-worker-contact/cup"
        mesh = np.load(p / "oo3d_object1.mesh.npz")
        tri = mesh["vertices"][mesh["faces"]]
        m = mesh["T"]
        aux = dict(mass=float(mesh["mass"]) or 0.1)
    else:
        k = TASKS[task][0]
        p = inputs(k)[0]
        (tri, m) = geometry(k)[0]["link0"]
        model = loadcache(json.load(open(p / "tracking.json"))["cache"])
        aux = dict(
            axis=model["axis"],
            origin=model["origin"] * model["scale"],
            q=np.load(p / "q-tracked.npy"),
        )
    return info, data, c, tri, m, aux
