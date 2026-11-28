"""Insert a reviewed, hash-verified pair into the existing standalone HTML without duplicating old media."""

import argparse
import base64
import hashlib
import json
import mmap
from pathlib import Path
import subprocess
from merge_task_view import header, js
from front_pairs import GROUP, STREAM, timeline

APPROVED = "已验收 · 机械臂与人手"


def publish(source, out, folder):
    read = lambda name: json.loads((folder / name).read_text())
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    meta = read("visual-review.json")
    dynamics = read("full.json")
    motion = read("kinematic-gate.json")
    ego = read("render-ego.json")
    front = read("render-front.json")
    trajectory = ego["source_trajectory_sha256"]
    digest = motion["worker_sha256"]
    assert (
        digest
        == ego["worker_sha256"]
        == front["worker_sha256"]
        == sha(folder / "worker.npz")
    )
    assert (
        trajectory
        == front["source_trajectory_sha256"]
        == meta["robot_trajectory_sha256"]
    )
    assert ego["source_stage_sha256"] == front["source_stage_sha256"]
    assert (
        ego["max_object_matrix_error"] < 1e-8
        and front["max_object_matrix_error"] < 1e-8
    )
    assert ego["fixed_eye"] and front["camera"] in {"front","frontal_overview"}
    assert motion["passed"] and dynamics["passed"] and meta["passed"]
    assert dynamics["worker_sha256"]==digest
    assert dynamics["probe_sha256"]==sha(folder/"probe.npz")
    assert dynamics["fixture_sha256"]==sha(folder/"fixture.npz")
    for name in ["robot", "ego", "front"]:
        assert sha(folder / (name + ".mp4")) == meta["sha256"][name]
    pts = timeline(folder / "robot.mp4")
    assert len(pts) == ego["frames"] == front["frames"]
    with source.open("rb") as fid, mmap.mmap(
        fid.fileno(), 0, access=mmap.ACCESS_READ
    ) as mapped:
        rows, groups, start, end = header(mapped)
        old = next(r for r in rows if r["group"] == GROUP and r["key"] == meta["key"])
        known = {r["sha"]: r["media"] for r in rows}
        fresh = []
        extra = []
        for name, caption, panel in [
            ("front", "正面", "Worker 正面"),
            ("ego", "第一人称", "Human ego"),
        ]:
            assert timeline(folder / (name + ".mp4")) == pts
            final = folder / ("robot-" + name + ".mp4")
            graph = "[0:v]scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1[l];[1:v]setsar=1[r];[l][r]hstack"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(folder / "robot.mp4"),
                    "-i",
                    str(folder / (name + ".mp4")),
                    "-filter_complex",
                    graph,
                    "-an",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "18",
                    "-preset",
                    "fast",
                    "-fps_mode",
                    "passthrough",
                    "-movflags",
                    "+faststart",
                    str(final),
                ],
                check=True,
            )
            assert timeline(final) == pts
            h = sha(final)
            if h not in known:
                known[h] = max(known.values()) + 1
                extra.append((known[h], final))
            result = dynamics["trials"][1]
            note = f"关闭抽屉驱动后，Worker 拉出 {result['achieved']} mm，源轨迹为 {result['requested']} mm。同场景移走手后为 {dynamics['trials'][0]['achieved']} mm。双手与场景碰撞几何的最大穿透为 {motion['solid_penetration_mm']} mm。"
            fresh.append(
                dict(
                    old,
                    group=APPROVED,
                    name=meta["title"],
                    version=caption,
                    panels=["机械臂", panel],
                    frames=len(pts),
                    width=1280,
                    height=360,
                    fps=30,
                    duration=len(pts) / 30,
                    key=meta["key"],
                    episode=meta["episode"],
                    sha=h,
                    media=known[h],
                    note=note,
                    marks=[
                        ["首次受力", result["first_force_frame"]],
                        ["开始运动", result["first_moving_frame"]],
                        ["完成", len(pts) - 1],
                    ],
                    origin=digest,
                    source_note="原始回放轨迹 SHA-256　" + trajectory,
                    instruction="机器人与 Worker 使用同一段源时间轴。页面显示轨迹配对回放，动力学数据来自独立的无驱动试验。",
                )
            )
        data = mapped.find(STREAM)
        last = mapped.rfind(b"</html>")
        assert end < data < last
        script = (
            mapped[end:data]
            .decode()
            .replace(
                "active.group==='机械臂与人手 · 同步检阅'&&active.group===r.group",
                "['机械臂与人手 · 同步检阅','已验收 · 机械臂与人手'].includes(active.group)&&active.group===r.group",
            )
        )
        updated = fresh + [
            r for r in rows if not (r["group"] == APPROVED and r["key"] == meta["key"])
        ]
        with out.open("wb") as dst:
            dst.write(mapped[:start])
            dst.write(
                (
                    js(updated)
                    + ", groups="
                    + js([APPROVED, *[g for g in groups if g != APPROVED]])
                    + script
                ).encode()
            )
            for i in range(data, last, 8 << 20):
                dst.write(mapped[i : min(i + (8 << 20), last)])
            for idx, file in extra:
                dst.write(
                    STREAM
                    + base64.b64encode(file.read_bytes())
                    + f"</script><script>receive({idx})</script>\n".encode()
                )
            dst.write(mapped[last:])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("folder", type=Path)
    publish(**vars(p.parse_args()))
