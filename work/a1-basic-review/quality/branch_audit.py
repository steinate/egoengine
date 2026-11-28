"""Run the same dense native-skin tests on an unpromoted physics candidate."""

from pathlib import Path
import os, sys
import quality, contacts, fit, batch
from quality import Human

if __name__ == "__main__":
    key = "hang_the_cup_on_rack_left_arm"
    home = quality.HERE
    branch = home / key / sys.argv[1]
    root = branch / "review"
    dest = root / key
    dest.mkdir(parents=True, exist_ok=True)
    for name, p in [
        ("worker.npz", branch / "worker.npz"),
        ("objects", home / key / "objects"),
    ]:
        if not (dest / name).exists():
            (dest / name).symlink_to(p)
    for mod in [quality, contacts, fit, batch]:
        mod.HERE = root
    h = Human()
    quality.audit(h, key, True)
    r = contacts.verify(h, key)
    print(r)
