"""Build the full-frame first-person comparisons for the original offline review."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
from build import DEST, MEDIA, read, sha, times, write_page

STUDY = DEST / "三项真人动作与物理验证"
OUT = DEST / "第一人称新旧对照"
HIST = DEST.parent / "关节机构操作-HOI精修"
VISUAL = {
    "drawer": "留意第 70 至 100 帧。新版先把手抬过下层前板，再把手指扣进内侧。手背遮住了指腹，单凭眼位画面很难判断扣紧程度。",
    "knob": "第 110 帧两版都形成了捏持，到第 200 帧手背遮住旋钮。两版外观接近，真正的差别在松开旋钮驱动后更容易看清。",
    "cup": "第 114 帧新版手指更靠近杯柄，第 218 帧起抬腕明显。切到无驱动对照，在第 245 帧附近回看杯子脱手。",
}
MARKS = {
    "drawer": [("越过前板", 70), ("手指就位", 100), ("向外拉动", 182)],
    "knob": [("预成形", 110), ("开始转动", 160), ("腕部遮挡", 200)],
    "cup": [("接近杯柄", 114), ("抬杯", 218), ("检查脱手", 245), ("松手", 329)],
}


def rel(p):
    return str(p.relative_to(DEST))


def make_pair(target, left, right, pts, crop=False):
    assert times(left) == times(right) == pts
    graph = (
        "[0:v]crop=iw/2:ih:0:0,setsar=1[a];" if crop else "[0:v]setsar=1[a];"
    ) + "[a][1:v]hstack=inputs=2"
    with TemporaryDirectory(dir=OUT) as tmp:
        dest = Path(tmp) / "clip.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(left),
                "-i",
                str(right),
                "-filter_complex",
                graph,
                "-an",
                "-c:v",
                "libx264",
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
                str(dest),
            ],
            check=True,
        )
        assert times(dest) == pts
        dest.replace(target)
    return rel(target)


def sync(row):
    key = row["key"]
    task = row.get("studyTask")
    old = HIST / "视频" / (key + ".mp4")
    new = DEST / "视频" / (key + ".mp4")
    if task:
        d = STUDY / task
        audit = read(d / "audit.json")
        old = d / "before.mp4"
        new = d / "after.mp4"
        assert audit["release_task"] == key and audit["frames"] == row["frames"]
        for name, digest in audit["sha256"].items():
            assert sha(d / name) == digest
        base, latest = audit["baseline_render"], audit["render"]
    else:
        base = read(HIST / "核验" / key / "render.json")
        latest = read(DEST / "核验" / key / "render.json")
        if key == "open_the_laptop":
            old = new
            new = DEST / "打开笔记本-拇指拨盖/Human-ego.mp4"
            base = latest
            latest = read(new.with_suffix(".json"))
    for k in (
        "source_trajectory_sha256",
        "source_stage_sha256",
        "frames",
        "ego_focal_mm",
    ):
        assert base[k] == latest[k], (key, k)
    pts = times(new)
    assert len(pts) == row["frames"]
    view = {"egoPair": make_pair(OUT / (key + "-新旧.mp4"), old, new, pts)}
    if task:
        orig = read(d / "fit.json")
        runs = read(d / "passive.json")
        nominal = {
            r["variant"]: r
            for r in runs
            if r["scope"] == "full" and r["friction"] == 0.65
        }
        metric = "object_rise_mm" if task == "cup" else "achieved"
        unit = "°" if task == "knob" else " mm"
        a = nominal["after"]
        b = nominal["before"]
        goal = a["source_rise_mm"] if task == "cup" else a["requested"]
        view.update(
            zoom=rel(d / "手型对照.mp4"),
            humanRef=rel(d / "真人参考.mp4"),
            three=rel(d / "compare.mp4"),
            passivePair=make_pair(
                OUT / (key + "-无驱动.mp4"), new, d / "unpowered.mp4", pts
            ),
            visual=VISUAL[task],
            markers=MARKS[task],
            trial=dict(
                figures=[
                    f"{b[metric]:g}{unit}",
                    f"{a[metric]:g}{unit}",
                    f"{goal:g}{unit}",
                ],
                result={
                    "drawer": "三档摩擦均拉开。",
                    "knob": "主参数下转动方向正确，低摩擦组转动不足。",
                    "cup": "杯子在搬运途中滑落，稳定持杯未通过。",
                }[task],
                force=a["normal_force_peak_N"],
                wrist=[
                    round(orig[v]["wrist_step_deg"], 2) for v in ("before", "after")
                ],
            ),
        )
        robotpath = make_pair(OUT / (key + "-机械臂.mp4"), d / "robot.mp4", new, pts)
        if task == "cup":
            view["pair"] = robotpath
        else:
            view["litPair"] = robotpath
            view["pair"] = make_pair(
                OUT / (key + "-头部相机.mp4"), DEST / row["pair"], new, pts, True
            )
    return key, view


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    base = read(MEDIA / "配对核验.json")
    items = {r["key"]: r.copy() for r in base}
    for t in VISUAL:
        audit = read(STUDY / t / "audit.json")
        key = audit["release_task"]
        row = items.setdefault(
            key,
            {
                "key": key,
                "name": "左手拿杯上架",
                "frames": audit["frames"],
                "episode": audit["episode"],
                "contacts": [],
            },
        )
        row["studyTask"] = t
    with ThreadPoolExecutor(3) as pool:
        views = dict(pool.map(sync, items.values()))
    for k in views:
        views[k].update(
            {
                f: v
                for f, v in items[k].items()
                if f in ("key", "name", "frames", "episode", "studyTask")
            }
        )
    out = OUT / "播放索引.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(views, ensure_ascii=False, indent=2))
    tmp.replace(out)
    write_page(base)
