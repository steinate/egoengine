"""Independent fixed-base, no-motor control and hand-contact trials for each contact phase."""

import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "three-task"))
from passive import run


def simulate(folder, isolated=False):
    report = []
    for path in sorted(folder.glob("window-*.npz")):
        z = dict(np.load(path))
        if isolated:
            z = {k: v for k, v in z.items() if not k.startswith("housing_")}
        key = folder.name
        mass = (
            0.12
            if key == "close_the_pot"
            else 0.035 if key == "close_the_package" else 0.55
        )
        v = np.concatenate([v for k, v in z.items() if k.startswith("obj_")])
        center = (v.max(0) + v.min(0)) / 2 - z["origin"]
        # The unknown hinge resistance must support the initial unloaded configuration.
        # Use a common upper bound of gravitational torque for the pair, including the no-hand control.
        g = z["T"][0, :3, :3].T @ np.array([0, 0, -9.81])
        max_gravity = (
            mass
            * np.linalg.norm(np.cross(z["axis"], g))
            * np.linalg.norm(np.cross(z["axis"], center))
        )
        resistance = max(0.012, 1.1 * max_gravity)
        tests = []
        for variant, mu in [
            ("before", 0.65),
            ("after", 0.65),
            ("no_hand", 0.65),
            ("after", 0.45),
        ]:
            r = run(
                "knob", z, variant, mu, hinge={"mass": mass, "resistance": resistance}
            )
            tests.append(
                {
                    k: r[k]
                    for k in (
                        "variant",
                        "friction",
                        "achieved",
                        "requested",
                        "rmse",
                        "normal_force_peak_N",
                        "trace",
                        "target",
                    )
                }
            )
        report.append(
            dict(
                start=int(z["frame0"]),
                end=int(z["frame0"] + z["e"]),
                mass_kg=mass,
                resistance_Nm=resistance,
                tests=tests,
            )
        )
    assert report
    (folder / ("无机身.json" if isolated else "动力学.json")).write_text(
        json.dumps(report, indent=1)
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with np.load(next(folder.glob("window-*.npz"))) as first:
        with_housing = "housing_pose" in first
    if with_housing:
        simulate(folder, isolated=True)
    simulate(folder)
