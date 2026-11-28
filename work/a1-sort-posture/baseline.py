"""Pin the incoming task to a file hash before a new Worker release switches the registry."""

import hashlib, json, shutil
from pathlib import Path


def freeze(run, key):
    root = run / "a1-sort-posture" / key
    root.mkdir(exist_ok=True, parents=True)
    reg = run / "a1-slim/published" / key
    cfg = root / "posture-seed-config.json"
    motion = root / "posture-seed.npz"
    if not cfg.exists():
        shutil.copyfile(reg / "config.json", cfg)
    info = json.loads(cfg.read_text())
    if not motion.exists():
        old = reg / "worker.npz"
        if hashlib.sha256(old.read_bytes()).hexdigest() != info["motion"]["sha256"]:
            raise ValueError("The registered Worker differs from the expected source.")
        shutil.copyfile(old, motion)
    assert hashlib.sha256(motion.read_bytes()).hexdigest() == info["motion"]["sha256"]
    return info, motion


if __name__ == "__main__":
    run = Path.cwd()
    for task in sorted((run / "a1-slim/published").glob("sort_the_rubbish*")):
        freeze(run, task.name)
