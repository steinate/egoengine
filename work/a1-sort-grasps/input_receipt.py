from pathlib import Path
import os, hashlib, json

run = Path.cwd()
root = Path(os.environ.get("A1_SORT_WORK", run / "a1-sort-grasps"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


for dr in sorted((root / "final").glob("sort_the_rubbish*")):
    cfg = json.loads((root / "seed" / dr.name / "config.json").read_text())
    scene = Path(cfg["source_scene"]).parent
    files = [
        scene / "trajectory.npz",
        scene / "asset-selection.json",
        scene / "scene-check.json",
    ]
    result = [dict(path=str(f), sha256=sha(f)) for f in files]
    (dr / "source-files.json").write_text(json.dumps(result, indent=1))
