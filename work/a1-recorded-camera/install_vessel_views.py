"""Verify frame registration and grasp metrics before installing the replacement replays."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install(base, staging):
    metadata = read(base / "body-view.json")
    files = []
    for key in (
        "watering_plants_left_arm",
        "pour_redwine_left_arm",
        "pour_redwine_right_arm",
    ):
        native = base / "tasks" / key
        reference = read(native / "render.json")
        if key.startswith("pour_redwine"):
            review = read(staging / key / "skin-check.json")["after"]
            assert review["peak_inside_mm"] <= 2 and review["opposed_fraction"] >= 0.99
            assert review["local_15_frames_deg"] < 40 and review["world_step_deg"] < 4
        else:
            review = read(staging / key / "review.json")["metrics"]["after"]
            assert (
                review["max_inside_mm"] <= 2
                and review["max_local_half_second_deg"] < 40
            )
            assert review["opposed_patch_fraction_6mm"] >= 0.99
        worker = read(staging / "tasks" / key / "input.json")["worker_sha256"]
        with np.load(native / "extrinsics.npz") as z:
            for view in ("tasks", "eyes", "overview"):
                new = staging / view / key
                m = read(new / "input.json")
                v = read(new / "render.json")
                assert m["worker_sha256"] == worker == v["inputs"][0]
                assert reference["inputs"][2:] == v["inputs"][2:]
                assert v["frames"] == reference["frames"] == m["frames"]
                assert (
                    v["max_pts_error_s"] < 0.001 and v["max_camera_matrix_error"] < 1e-7
                )
                assert (
                    sha(new / "extrinsics.npz") == v["inputs"][1]
                    and sha(new / "pair.mp4") == v["output_sha256"]
                )
                with np.load(new / "extrinsics.npz") as t:
                    for col in (
                        z.files if view == "tasks" else ["timestamp_s", "frame_index"]
                    ):
                        np.testing.assert_array_equal(z[col], t[col])
                files.append((new, base / view / key))
        metadata[key]["eye_alternate"] = True
    for new, dest in files:
        dest.mkdir(exist_ok=True, parents=True)
        for name in ("pair.mp4", "render.json", "extrinsics.npz", "input.json"):
            tmp = dest / (name + ".new")
            shutil.copyfile(new / name, tmp)
            tmp.replace(dest / name)
    tmp = base / "body-view.new"
    tmp.write_text(json.dumps(metadata, indent=1))
    tmp.replace(base / "body-view.json")
    print("Verified and installed", len(files), "streams", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("staging", type=Path)
    args = p.parse_args()
    install(args.base, args.staging)
