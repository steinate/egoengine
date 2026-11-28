from slip import measure
from solve_hoi import *
from scipy.spatial.transform import Rotation
import sys


def go():
    results = {}
    h = Human()
    for k in MODES:
        pick = json.load(open(HERE / k / "choice.json"))
        v = pick["variant"]
        folder = HERE / (k + "-" + v)
        clip = dict(np.load(folder / "worker.npz"))
        if not (folder / "slip.json").exists():
            from contextlib import redirect_stdout

            with redirect_stdout(sys.stderr):
                measure(k, v)
        old = dict(np.load(SOURCE / k / "worker.npz"))
        src, ep = inputs(k)
        raw = np.load(src / "trajectory.npz")
        same = np.array_equal(
            clip["time"], raw["published_timestamp_s"]
        ) and np.array_equal(clip["source_frame"], raw["frame_index"])
        assert same
        angles = {}
        for side in ("L", "R"):
            j = h.idx(side + "_Hand")
            rot = Rotation.from_matrix(
                h.rest[j, :3, :3].T @ clip["local"][:, j, :3, :3]
            )
            steps = np.rad2deg((rot[1:] * rot[:-1].inv()).magnitude())
            angles[side] = dict(
                max_frame_step_deg=round(float(steps.max()), 2),
                worst_step_frame=int(steps.argmax() + 1),
                p95_abs_YXZ_deg=np.round(
                    np.quantile(abs(rot.as_euler("YXZ", degrees=True)), 0.95, axis=0), 1
                ).tolist(),
            )
        results[k] = dict(
            variant=v,
            source=json.load(open(src / "source.json"))["table"],
            native_time_verified=bool(same),
            same_eye_as_previous=bool(np.array_equal(clip["ego"], old["ego"])),
            camera_shift_m=np.round(clip["ego"][:3, 3] - old["ego"][:3, 3], 4).tolist(),
            wrist=angles,
            slip=json.load(open(folder / "slip.json")),
        )
    print(json.dumps(results))


if __name__ == "__main__":
    go()
