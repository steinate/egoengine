"""Build a local, frame-locked comparison of the recorded robot and retargeted Worker."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import shlex
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
DEST = Path.home() / "Downloads/InternData-A1-按发布任务配对/关节机构操作-动作连续性"
MEDIA = DEST / "机器人对照素材"
SSH = [
    "ssh",
    "-o",
    "ConnectTimeout=10",
    "-o",
    "ControlMaster=auto",
    "-o",
    "ControlPath=/tmp/hoi-robot-compare-ssh",
    "-o",
    "ControlPersist=180",
    "ego-data",
]


def read(path):
    return json.loads(path.read_text())


def capture(cmd, **kwargs):
    for attempt in range(4):
        try:
            return subprocess.check_output(SSH + [cmd], timeout=60, **kwargs)
        except (subprocess.SubprocessError, OSError):
            if attempt == 3:
                raise
            time.sleep(1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def times(path):
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_frames",
                "-show_entries",
                "frame=best_effort_timestamp_time",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    return [float(f["best_effort_timestamp_time"]) for f in data["frames"]]


def build(row, src):
    key = row["key"]
    robot = MEDIA / (key + "-robot.mp4")
    if not robot.exists() or sha(robot) != src["sha256"]:
        content = capture("cat " + shlex.quote(src["path"]))
        assert hashlib.sha256(content).hexdigest() == src["sha256"]
        robot.write_bytes(content)
    rt = times(robot)
    assert len(rt) == row["frames"], (key, len(rt), row["frames"])

    def pair(human, suffix):
        ht = times(human)
        assert len(ht) == len(rt)
        # The published frame index is the playback clock, regardless of the raw preview's encoded fps.
        residual = max(abs((p - ht[0]) - i / 30) for i, p in enumerate(ht))
        assert residual < 0.00001
        out = MEDIA / (key + suffix + ".mp4")
        with tempfile.TemporaryDirectory(dir=MEDIA) as tmp:
            dst = Path(tmp) / "pair.mp4"
            normalize = "settb=1/30,setpts=N,scale=640:360:force_original_aspect_ratio=decrease:force_divisible_by=2,pad=640:360:(ow-iw)/2:(oh-ih)/2:black,setsar=1"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(robot),
                    "-i",
                    str(human),
                    "-filter_complex",
                    f"[0:v]{normalize}[r];[1:v]{normalize}[h];[r][h]hstack=2",
                    "-an",
                    "-r",
                    "30",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "17",
                    "-g",
                    "30",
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
            pts = times(dst)
            assert (
                len(pts) == len(ht)
                and max(abs(a - b) for a, b in zip(pts, ht)) < 0.00001
            )
            dst.replace(out)
        return str(out.relative_to(DEST))

    human = DEST / "视频" / (key + ".mp4")
    assert sha(human) == read(DEST / "核验" / key / "下载核验.json")["sha256"]
    row["pair"] = pair(human, "-pair")
    if key == "open_the_laptop":
        row["side"] = pair(DEST / "视频/打开笔记本-侧视.mp4", "-side")
    row["source_fps"] = (len(rt) - 1) / (rt[-1] - rt[0])
    row["raw_pts_error"] = max(abs((p - rt[0]) - i / 30) for i, p in enumerate(rt))
    row["source"] = src["path"]
    print(
        "verified",
        key,
        len(rt),
        round(row["source_fps"], 2),
        round(row["raw_pts_error"], 5),
        flush=True,
    )
    return row


def main():
    rows = read(DEST / "逐任务运动与接触.json")
    MEDIA.mkdir(exist_ok=True)
    query = []
    for row in rows:
        r = read(DEST / "核验" / row["key"] / "render.json")
        query.append(
            dict(
                key=row["key"],
                episode=row["episode"],
                frames=row["frames"],
                trajectory=r["source_trajectory_sha256"],
                stage=r["source_stage_sha256"],
            )
        )
    code = (HERE / "read_sources.py").read_text()
    sources = json.loads(
        capture("python3 -c " + shlex.quote(code), input=json.dumps(query).encode())
    )
    (MEDIA / "来源.json").write_text(json.dumps(sources, indent=2, ensure_ascii=False))
    with ThreadPoolExecutor(max_workers=3) as pool:
        data = list(pool.map(build, rows, sources))
    (MEDIA / "配对核验.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
    write_page(data)


def write_page(data):
    # Preserve the latest validated same-camera clips when regenerating the local page.
    tasks = {row["key"]: row.copy() for row in data}
    for key, row in tasks.items():
        for receipt in (
            MEDIA / "同机位重渲染" / (key + ".json"),
            DEST / "打开笔记本-拇指拨盖/配对更新.json" if key == "open_the_laptop" else None,
        ):
            if receipt and receipt.is_file():
                row.update(read(receipt))

    for index in (
        DEST / "第一人称新旧对照/播放索引.json",
        DEST / "门与盖片接触修正/索引.json",
        DEST / "肘腕稳定性/索引.json",
    ):
        if index.is_file():
            for key, clips in read(index).items():
                tasks.setdefault(key, {}).update(clips)

    playlist = []
    for key, row in tasks.items():
        for field in ("litPair", "pair"):
            path = row.get(field)
            if path and (DEST / path).is_file():
                break
        else:
            raise FileNotFoundError(f"缺少机械臂与 Human ego 对照视频 {key}")
        playlist.append(dict(key=key, name=row["name"], src=path, frames=row["frames"]))
    page = (HERE / "review.html").read_text().replace(
        "/*PAIR_DATA*/[]", json.dumps(playlist, ensure_ascii=False).replace("</", "<\\/")
    )
    target = DEST / "机器人与Human-ego对照.html"
    with tempfile.NamedTemporaryFile(mode="w", dir=DEST, delete=False) as tmp:
        tmp.write(page)
    Path(tmp.name).replace(target)


if __name__ == "__main__":
    main()
