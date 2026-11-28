from pathlib import Path
import sys
import numpy as np

run = Path.cwd()
sys.path.insert(0, str(run / "a1-joint-replan/code"))
from joints import Rig, read

k = "open_the_microwave_from_scratch"


def load():
    h = Rig(run)
    z = np.load(run / "a1-joint-replan/final" / k / "worker.npz")
    d = dict(z)
    a = np.load(run / "a1-recorded-camera/tasks" / k / "extrinsics.npz")
    return h, d, a


if __name__ == "__main__":
    h, d, a = load()
    g = h.fk(d["local"], d["world_transform"])
    cam = a["T_world_from_camera_cv"]
    np.set_printoptions(precision=2, suppress=True)
    print(list(a), len(g))
    print("X,Y,Z world in cm relative to camera")
    for i in [0, 170, 250, 315, 373, 415, 550, 640, 700, 760, 830]:
        print(
            i,
            np.round(
                (
                    g[
                        i,
                        [
                            h.idx("R_" + n)
                            for n in ["Upperarm", "Forearm", "Hand", "Index3"]
                        ],
                        :3,
                        3,
                    ]
                    - cam[i, :3, 3]
                )
                * 100,
                1,
            ).tolist(),
        )
    print(h.names)
