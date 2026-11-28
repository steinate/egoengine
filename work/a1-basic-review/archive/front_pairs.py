"""Make the offline archive open on synchronized comparisons, retaining the embedded collection."""

import argparse
import base64
from collections import defaultdict
import hashlib
import json
import mmap
from pathlib import Path
import subprocess
from merge_task_view import ARCHIVE, header, js

GROUP = "机械臂与人手 · 同步检阅"
STREAM = b'<script type="application/octet-stream">'
FRONT = ["机械臂", "Worker 正面"]
EGO = ["机械臂", "Human ego"]


def timeline(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "csv=p=0",
            str(path),
        ]
    )
    return [
        float(line.split(",")[0])
        for line in raw.decode().splitlines()
        if line.strip(", ")
    ]


def prepare(row, view, cache):
    source = Path.home() / "Downloads" / row["origin"]
    report = json.loads((source.parent / "核验" / (source.stem + ".json")).read_text())
    assert report["fixed_eye"] and abs(report["front_roll_deg"]) < 1
    assert (
        report["max_object_matrix_error"] < 1e-5 and report["frames"] == row["frames"]
    )
    assert hashlib.sha256(source.read_bytes()).hexdigest() == row["sha"]
    dest = cache / (row["sha"] + "-" + view + ".mp4")
    h, w = 360, 640
    assert row["width"] == 3 * w and row["height"] in (394, 396)
    header_height = row["height"] - h
    if not dest.exists():
        x = 2 * w if view == "front" else w
        graph = f"[0:v]split[a][b];[a]crop={w}:{h}:0:{header_height}[l];[b]crop={w}:{h}:{x}:{header_height}[r];[l][r]hstack"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                str(source),
                "-filter_complex",
                graph,
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-fps_mode",
                "passthrough",
                "-y",
                str(dest),
            ],
            check=True,
        )
    source_pts = timeline(source)
    if len(source_pts) != row["frames"] or timeline(dest) != source_pts:
        raise ValueError(f"frame timing mismatch: {source}")
    return (
        dict(
            row,
            group=GROUP,
            version="正面" if view == "front" else "第一人称",
            panels=FRONT if view == "front" else EGO,
            width=2 * w,
            height=h,
            sha=hashlib.sha256(dest.read_bytes()).hexdigest(),
            origin=row["origin"],
            note="历史动作检阅。两栏来自同一合成片的同一帧。固定正面机位的横滚为 0°。完整接触与无驱动力学待验收。",
            source_note="配对轨迹 SHA-256　" + report["source_trajectory_sha256"],
        ),
        dest,
    )


def build(src, out, cache):
    cache.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as file, mmap.mmap(
        file.fileno(), 0, access=mmap.ACCESS_READ
    ) as m:
        rows, groups, start, end = header(m)
        originals = [r for r in rows if r["group"] != GROUP]
        valid = [
            r
            for r in originals
            if r["group"]
            in (
                "基础操作 · 本轮",
                "基础操作 · 历史",
                "抓取与放置",
                "关节机构操作",
                "长程任务",
            )
        ]
        pairs = defaultdict(list)
        triples = {}
        for r in valid:
            if r["panels"] == EGO:
                pairs[r["key"]].append(r)
            if len(r["panels"]) == 3 and r["origin"].startswith(
                ("InternData-A1-Worker接触抓取/", "InternData-A1-接触时序扩测/")
            ):
                if r["key"] not in triples or r["origin"].startswith(
                    "InternData-A1-接触时序扩测/"
                ):
                    triples[r["key"]] = r
        # Some early verified triples were filed in a different display group.
        for r in originals:
            if len(r["panels"]) == 3 and r["origin"].startswith(
                "InternData-A1-接触时序扩测/"
            ):
                triples[r["key"]] = r
            elif len(r["panels"]) == 3 and r["origin"].startswith(
                "InternData-A1-Worker接触抓取/"
            ):
                triples.setdefault(r["key"], r)
        selected = []
        extras = []
        known = {r["sha"]: r["media"] for r in rows}
        for r in triples.values():
            for view in ["front", "ego"]:
                v, p = prepare(r, view, cache)
                if v["sha"] not in known:
                    known[v["sha"]] = max(known.values()) + 1
                    extras.append((known[v["sha"]], p))
                selected.append(dict(v, media=known[v["sha"]]))
        for key, options in pairs.items():
            if key in triples:
                continue
            r = min(
                options,
                key=lambda v: (
                    v["group"] != "基础操作 · 本轮",
                    not any(
                        s in v["version"]
                        for s in ["肘腕稳定", "拇指拨盖", "真人参考拟合后", "接触精修"]
                    ),
                    v["media"],
                ),
            )
            selected.append(
                dict(
                    r,
                    group=GROUP,
                    version="第一人称 · " + r["version"],
                    note="历史动作检阅。"
                    + (r.get("note") or "完整接触与无驱动力学待验收。"),
                )
            )
        dat = m.find(STREAM)
        last = m.rfind(b"</html>")
        assert start < end < dat < last and src.resolve() != out.resolve()
        head = m[:start].decode()
        # Keep coverage/discovery tools in the existing page.
        head = head.replace(
            "<h1>机械臂与 Human ego</h1>", "<h1>机械臂与人手 · 同步检阅</h1>"
        )
        bootstrap = (
            m[end:dat]
            .decode()
            .replace(
                "||rows.find(r=>r.group===groups[0]&&r.key==='insert_the_flower_in_vase_left_arm')||rows[0]",
                "||rows[0]",
            )
        )
        # A viewer inspecting a pinch can change camera without losing that frame.
        original_set = "function setSrc(r,play){const url=files.get(r.media);if(!url)return;clip.src=url;clip.load();if(play)clip.play().catch(()=>{})}"
        new_set = """let syncTime=null;
function setSrc(r,play){const url=files.get(r.media);if(!url)return;
const time=syncTime;syncTime=null;clip.onloadedmetadata=()=>{if(active!==r)return;
if(time!==null)clip.currentTime=Math.min(time,(r.frames-.5)/r.fps);
if(play)clip.play().catch(()=>{})};clip.src=url;clip.load()}"""
        if original_set in bootstrap:
            bootstrap = bootstrap.replace(original_set, new_set)
            bootstrap = bootstrap.replace(
                "if(!r)return;active=r;group=r.group;",
                """if(!r)return;
const samePair=active&&active!==r&&active.group==='机械臂与人手 · 同步检阅'&&active.group===r.group&&active.origin===r.origin&&active.frames===r.frames&&clip.readyState>=2;
syncTime=samePair?clip.currentTime:null;if(samePair)play=!clip.paused;
active=r;group=r.group;""",
            )
        default_metadata = "$('meta').textContent=r.frames"
        if default_metadata in bootstrap:
            bootstrap = bootstrap.replace(
                default_metadata,
                "$('meta').textContent=(r.group==='机械臂与人手 · 同步检阅'?'历史检阅 · 动作待完整物理验收 · ':'')+r.frames",
            )
        with out.open("wb") as f:
            f.write(
                (
                    head
                    + js(selected + originals)
                    + ", groups="
                    + js([GROUP] + [g for g in groups if g != GROUP])
                    + bootstrap
                ).encode()
            )
            for i in range(dat, last, 8 << 20):
                f.write(m[i : min(i + (8 << 20), last)])
            for mid, p in extras:
                f.write(
                    STREAM
                    + base64.b64encode(p.read_bytes())
                    + f"</script><script>receive({mid})</script>\n".encode()
                )
            f.write(m[last:])
        print(
            len({v["key"] for v in selected}),
            "paired tasks,",
            len(triples),
            "with a calibrated frontal camera",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("cache", type=Path)
    build(ARCHIVE, **vars(p.parse_args()))
