"""Verify the external solver/model sources used by this adapter."""

import hashlib
import json
from pathlib import Path


def verify(root, names):
    root = Path(root)
    lock = json.loads(Path(__file__).with_name("upstream-lock.json").read_text())
    for name in names:
        for relative, expected in lock[name]["files"].items():
            file = root / name / relative
            actual = hashlib.sha256(file.read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError("Pinned upstream source mismatch: " + str(file))
    return {name: lock[name] for name in names}
