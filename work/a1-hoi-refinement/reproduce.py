"""Rebuild one delivered Worker motion from its installed A1 scene and published episode."""

import argparse
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUPPORTED = (
    json.loads((HERE.parent / "a1-articulation/selected.json").read_text())
    if (HERE.parent / "a1-articulation/selected.json").exists()
    else None
)


def run(key):
    def python(file, *args):
        subprocess.run(
            ["bash", str(HERE / "runtime.sh"), str(HERE / (file + ".py")), key, *args],
            cwd=HERE,
            check=True,
        )

    if (
        key == "close_the_laptop"
        and not (HERE / "inputs" / key / "contact.npz").exists()
    ):
        subprocess.run(
            ["bash", str(HERE / "runtime.sh"), str(HERE / "laptop.py")],
            cwd=HERE,
            check=True,
        )
    microwave_open = key.startswith("open_the_microwave")
    if microwave_open:
        python("solve_hoi", "--iterations", "460")
        python("polish", "motion")
        python("contact_fit", "motion-polished")
    else:
        python("solve_hoi", "--iterations", "360")
        if key == "heat_the_food_in_the_microwave":
            python("polish", "final")
            python("contact_fit", "polished")
        else:
            python("contact_fit", "final")
    version = "contact"
    if key in (
        "open_the_laptop",
        "close_the_electriccooker",
        "rotate_the_left_hearth_right_arm_clockwise",
    ):
        python("contact_fit", "contact", "effort")
        version = "effort"
    elif key == "heat_the_food_in_the_microwave":
        python("contact_fit", "contact", "lateral")
        python("contact_fit", "lateral", "load")
        python("polish", "load")
        python("combine", "lateral,load,contact,final,load-polished")
        version = "combined"
    elif key == "open_the_microwave_from_scratch":
        python("ergonomic", "contact")
        python("contact_fit", "ergo", "wrist")
        python("polish", "wrist")
        python("settle", "wrist-polished")
        python("combine", "settled,wrist-polished,wrist", "merged")
        version = "merged"
    # A new workspace may not have a previously reviewed candidate.
    choice = HERE / key / "choice.json"
    choice.parent.mkdir(exist_ok=True)
    if not choice.exists():
        choice.write_text(json.dumps(dict(task=key, variant=None)))
    subprocess.run(["bash", str(HERE / "adopt.sh"), key, version], cwd=HERE, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=SUPPORTED)
    run(parser.parse_args().task)
