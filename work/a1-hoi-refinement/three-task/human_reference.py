"""Extract pose descriptors from one inspected EgoDex interval per selected release task."""

from pathlib import Path
import json, sys
import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

REFERENCES = {
    "drawer": ("insert_remove_drawer-0", "left", (0, 10, 40, 48)),
    "knob": ("screw_unscrew_fingers_fixture-1", "right", (79, 126, 150, 160)),
    "cup": ("insert_remove_cups_from_rack-0", "right", (0, 19, 44, 62)),
}


def angle(a, b):
    cos = (a * b).sum(-1) / (
        np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    ).clip(1e-9)
    return np.arccos(np.clip(cos, -1, 1))


def extract(root, out):
    out.mkdir(exist_ok=True)
    for key, (clip, side, anchors) in REFERENCES.items():
        with h5py.File(root / (clip + ".hdf5")) as f:
            joints = f["transforms"]

            def point(n):
                return joints[side + n][:, :3, 3]

            chain = []
            for digit in (
                "Thumb",
                "IndexFinger",
                "MiddleFinger",
                "RingFinger",
                "LittleFinger",
            ):
                xyz = [
                    point(digit + s)
                    for s in ("Knuckle", "IntermediateBase", "IntermediateTip", "Tip")
                ]
                chain.append(
                    np.stack(
                        [
                            angle(xyz[1] - xyz[0], xyz[2] - xyz[1]),
                            angle(xyz[2] - xyz[1], xyz[3] - xyz[2]),
                        ],
                        axis=-1,
                    )
                )
            hand = joints[side + "Hand"][:, :3, :3]
            arm = joints[side + "Forearm"][:, :3, :3]
            rel = Rotation.from_matrix(arm.transpose(0, 2, 1) @ hand)
            wrist = (rel[anchors[1]].inv() * rel).as_rotvec()
            np.savez(
                out / (key + ".npz"),
                curl=gaussian_filter1d(np.stack(chain, 1), 2, axis=0),
                wrist=gaussian_filter1d(wrist, 2, axis=0),
                phase=anchors,
                source=clip,
                hand=side,
            )


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
