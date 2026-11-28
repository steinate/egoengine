"""Run on the replay host. Bind the recorded robot camera to the selected Worker take."""

import hashlib
import json
import sys
from pathlib import Path

root = Path("/mnt/data/pengjiaqi/egoengine-workspace/run")
rows = json.load(sys.stdin)
for row in rows:
    key = row["key"]
    replaced = key == "close_the_laptop"
    base = root / "a1-hoi-refinement" if replaced else root
    src = (base / "inputs" if replaced else root / "a1-articulation") / key
    replay = base / "a1-five-replays" / ("art_" + key)
    raw = json.loads((src / "source.json").read_text())
    recorded = Path(raw["video"])
    if raw.get("release_archive") and not raw.get("raw"):
        assert raw["video_stem"] == row["episode"] and recorded.name in (
            "head.mp4",
            "head.decoded.mp4",
        )
        recorded = src / "head.mp4"
    else:
        assert recorded.parent.name == "images.rgb.head"
    assert (
        Path(raw["table"]).stem == row["episode"] and int(raw["rows"]) == row["frames"]
    )
    for file in [src / "trajectory.npz", replay / "trajectory.npz"]:
        assert hashlib.sha256(file.read_bytes()).hexdigest() == row["trajectory"], (
            key,
            file,
        )
    assert (
        hashlib.sha256((replay / "replay.usdc").read_bytes()).hexdigest()
        == row["stage"]
    )
    row.update(
        path=str(recorded),
        table=raw["table"],
        sha256=hashlib.sha256(recorded.read_bytes()).hexdigest(),
        bytes=recorded.stat().st_size,
    )
print(json.dumps(rows))
