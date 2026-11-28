import hashlib, json, tarfile
from pathlib import Path

D = Path(__file__).resolve().parent


def export():
    status = []
    for ch in sorted(D.glob("*/choice.json")):
        choice = json.loads(ch.read_text())
        key = choice["task"]
        v = choice["variant"]
        src = D / (key + "-" + v)
        if not (src / "render.json").exists():
            continue
        tar = src / "deliverable.tar"
        files = [
            "retarget.json",
            "holdout.json",
            "interaction.json",
            "windows.json",
            "render.json",
            "check.jpg",
            "ego.mp4",
        ]
        if key != "close_the_laptop":
            files.append("previous-holdout.json")
        if (src / "slip.json").exists():
            files.append("slip.json")
        if not tar.exists() or tar.stat().st_mtime < max(
            [ch.stat().st_mtime] + [(src / f).stat().st_mtime for f in files]
        ):
            with tarfile.open(tar.with_suffix(".work"), "w") as ar:
                for f in files:
                    ar.add(src / f, arcname=f)
                ar.add(ch, arcname="choice.json")
            tar.with_suffix(".work").replace(tar)
        status.append(
            dict(
                key=key,
                v=v,
                size=tar.stat().st_size,
                video_sha=hashlib.sha256((src / "ego.mp4").read_bytes()).hexdigest(),
                worker_sha=json.loads((src / "render.json").read_text())[
                    "worker_sha256"
                ],
                sha=hashlib.sha256(tar.read_bytes()).hexdigest(),
            )
        )
    print(json.dumps(status))


if __name__ == "__main__":
    export()
