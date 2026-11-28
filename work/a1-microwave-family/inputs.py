"""Snapshot path provenance before publishing a replacement pose into the active registry."""

from pathlib import Path
import json, hashlib, shutil, os


def main():
    run = Path.cwd()
    reg = run / "a1-slim/published"
    base = run / "a1-microwave-family/input"
    for f in sorted(reg.glob("*microwave*/config.json")):
        k = f.parent.name
        if "from_scratch" in k:
            continue
        dest = base / k
        dest.mkdir(parents=True, exist_ok=True)
        if not (dest / "config.json").exists():
            shutil.copyfile(f, dest / "config.json")
        cfg = json.loads((dest / "config.json").read_text())
        worker = run / cfg["matched_motion_path"] / "worker.npz"
        assert (
            hashlib.sha256(worker.read_bytes()).hexdigest() == cfg["motion"]["sha256"]
        )
        for label, src in [("worker.npz", worker)] + [
            (
                "views/" + v + "/extrinsics.npz",
                (f.parent / "views" / v / "extrinsics.npz").resolve(),
            )
            for v in cfg["views"]
        ]:
            dst = dest / label
            dst.parent.mkdir(exist_ok=True, parents=True)
            if not dst.exists():
                dst.symlink_to(src)


if __name__ == "__main__":
    main()
