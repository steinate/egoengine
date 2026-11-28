"""Export verified same-camera robot renders and update the offline page as each take finishes."""

import hashlib
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from build import DEST, MEDIA, capture, read, times, write_page

REMOTE = "/mnt/data/pengjiaqi/egoengine-workspace/run/a1-hoi-refinement/robot-review"
OUT = MEDIA / "同机位重渲染"


def transfer(row, focus=False):
    key = row["key"]
    tag = key + ("-grip" if focus else "")
    folder = REMOTE + "/" + tag
    receipt = OUT / (tag + ".json")
    if receipt.exists():
        result = read(receipt)
        if all(
            (DEST / result[k]).is_file()
            for k in ("litPair", "litSide", "focusPair")
            if k in result
        ):
            return dict(row, **result)
    if (
        capture("test -s " + folder + "/complete.json && echo yes || echo no").strip()
        != b"yes"
    ):
        return row
    info = json.loads(capture("cat " + folder + "/complete.json"))
    assert info["frames"] == row["frames"]
    result = {"family": info["family"], "fk": info["arm_fk_max_m_deg"]}
    for name, human, field in [
        ("Eye", DEST / "视频" / (key + ".mp4"), "focusPair" if focus else "litPair")
    ] + (
        [("Side", DEST / "视频/打开笔记本-侧视.mp4", "litSide")]
        if row.get("side") and not focus
        else []
    ):
        src = folder + "/" + name + ".mp4"
        checksum = capture("sha256sum " + src).split()[0].decode()
        with tempfile.TemporaryDirectory(dir=OUT) as scratch:
            robot = Path(scratch) / "robot.mp4"
            content = capture("cat " + src)
            assert hashlib.sha256(content).hexdigest() == checksum
            robot.write_bytes(content)
            assert len(times(robot)) == row["frames"] and times(robot) == times(human)
            dst = Path(scratch) / "result.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(robot),
                    "-i",
                    str(human),
                    "-filter_complex",
                    "[0:v][1:v]hstack=2",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-g",
                    "30",
                    "-crf",
                    "17",
                    "-preset",
                    "veryfast",
                    "-threads",
                    "3",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(dst),
                ],
                check=True,
            )
            assert times(dst) == times(robot)
            final = OUT / (tag + "-" + name + ".mp4")
            dst.replace(final)
            result[field] = str(final.relative_to(DEST))
        result[name + "RobotSHA256"] = checksum
    receipt.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(key, "verified", flush=True)
    return dict(row, **result)


def collect(focus=False):
    OUT.mkdir(exist_ok=True, parents=True)
    rows = read(MEDIA / "配对核验.json")
    with ThreadPoolExecutor(max_workers=2) as pool:
        if focus:
            sources = read(MEDIA / "来源.json")
            franka = {s["key"] for s in sources if "/franka/" in s["table"]}
            rows = [r for r in rows if r["key"] in franka]
        data = list(pool.map(lambda row: transfer(row, focus), rows))
    write_page(read(MEDIA / "配对核验.json"))
    return sum(bool(r.get("focusPair" if focus else "litPair")) for r in data), len(
        data
    )


if __name__ == "__main__":
    import sys, time

    while True:
        count, total = collect("--focus" in sys.argv)
        print(count, total, flush=True)
        if count == total:
            break
        time.sleep(18)
