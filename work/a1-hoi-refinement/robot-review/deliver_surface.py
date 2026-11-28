"""Attach independently audited door and lid comparisons to the existing review."""

import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build import DEST, MEDIA, capture, read, sha, times, write_page
from sync_ego import make_pair, rel

REMOTE = "/mnt/data/pengjiaqi/egoengine-workspace/run/a1-hoi-refinement"
OUT = DEST / "门与盖片接触修正"
TASKS = {
    "open_the_microwave_from_scratch": (
        "surface-grip",
        "微波炉 · 两次抓取",
        (456, 332, 148, 28),
        "留意松手后再次靠近时，手停在突出的把手处，袖口是否遮住门沿。",
    ),
    "open_the_microwave_right_arm_part1": (
        "surface-grip",
        "微波炉 · 右手",
        (336, 236, 174, 124),
        "观察拇指和其余手指是否从两侧围住把手，以及拉动时手掌与门板的间距。",
    ),
    "close_the_package": (
        "surface-pads",
        "合上包装箱",
        (310, 186, 168, 70),
        "先看右手折第一片，再看左手折第二片。第 98 帧附近看右手指腹落点，第 363 帧起看左手是否随盖面压下。原场景的纸箱有一层 USD 引用缺失，两版均使用可加载的盖片。",
    ),
    "close_the_pot": (
        "surface-top",
        "盖锅盖",
        (246, 150, 210, 105),
        "观察食指、中指和无名指从上方落在盖面，再随盖子向下压。这个资产的盖面没有顶部提手。",
    ),
}


def closeup(out, old, new, pts, rect):
    c = "crop=" + ":".join(map(str, rect)) + ",scale=640:-2,setsar=1"
    tmp = out.with_suffix(".tmp.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(old),
            "-i",
            str(new),
            "-filter_complex",
            f"[0:v]{c}[l];[1:v]{c}[r];[l][r]hstack",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-threads",
            "3",
            "-movflags",
            "+faststart",
            str(tmp),
        ],
        check=True,
    )
    assert times(tmp) == pts
    tmp.replace(out)
    return rel(out)


def deliver(row, probes):
    key = row["key"]
    variant, label, rect, guide = TASKS[key]
    folder = OUT / key
    folder.mkdir(parents=True, exist_ok=True)
    src = f"{REMOTE}/{key}-{variant}"
    names = [
        "render.json",
        "ego.mp4",
        "fit.json",
        "surface-audit.json",
        "retarget.json",
    ]
    door = "microwave" in key
    if not door:
        names.append("faces.json")
    hashes = capture(f"cd {src} && sha256sum " + " ".join(names)).decode().splitlines()
    for line in hashes:
        digest, name = line.split()
        p = folder / name
        if not p.exists() or sha(p) != digest:
            tmp = p.with_suffix(".download")
            tmp.write_bytes(capture(f"cat {src}/{name}"))
            assert sha(tmp) == digest
            tmp.replace(p)
    before = DEST / "视频" / (key + ".mp4")
    after = folder / "ego.mp4"
    old = read(DEST / "核验" / key / "render.json")
    new = read(folder / "render.json")
    for field in [
        "frames",
        "fixed_eye",
        "source_trajectory_sha256",
        "source_stage_sha256",
        "ego_focal_mm",
    ]:
        assert old[field] == new[field], (key, field)
    assert new["max_object_matrix_error"] == 0 and new["fixed_eye"]
    pts = times(after)
    assert pts == times(before) and len(pts) == row["frames"]
    info = {
        "egoPair": make_pair(folder / "新旧第一人称.mp4", before, after, pts),
        "zoom": closeup(folder / "手型放大.mp4", before, after, pts, rect),
    }
    info["pair"] = make_pair(
        folder / "机械臂头部与新版.mp4", DEST / row["pair"], after, pts, True
    )
    for f, suffix in [("litPair", ""), ("focusPair", "-grip")]:
        path = MEDIA / "同机位重渲染" / (key + suffix + ".json")
        if path.exists():
            info[f] = make_pair(
                folder / (f + ".mp4"), DEST / read(path)[f], after, pts, True
            )
    a = read(folder / "surface-audit.json")
    labels = (
        ["首次", "重抓"]
        if key.endswith("scratch")
        else ["左手", "右手"] if key == "close_the_package" else ["作用阶段"]
    )
    marks = []
    metrics = []
    for l, b, n in zip(labels, a["before"]["rows"], a["after"]["rows"]):
        marks.extend(
            [(l + "就位", n["start"]), (l + "途中", (n["start"] + n["end"]) // 2)]
        )
        metrics.append(
            [l + " · 三指贴合", f"{b['all_three_pct']:g}% → {n['all_three_pct']:g}%"]
        )
    if door:
        metrics.append(
            [
                "越过门板 2 mm 的帧数",
                f"{a['before']['door_frames_over_2mm']} → {a['after']['door_frames_over_2mm']}",
            ]
        )
        geo = f"全片手及衣袖越过门板前表面的最大深度为 {a['after']['door_envelope_mm']:g} mm。全景体素碰撞检查的手部最大深度为 {a['after']['skin_peak_mm']:g} mm，包含把手与机身。"
    else:
        fv = read(folder / "faces.json")["after"]
        metrics.append(
            [
                "深入对应盖片超过 1 mm",
                f"{sum(x['frames_inside_gt_1mm'] for x in fv)} 帧",
            ]
        )
        geo = "已用上下两面射线检查了活动手及袖口与对应盖片的位置。"
    source = probes / key
    isolated = (source / "无机身.json") if door else (source / "动力学.json")
    ds = read(isolated)
    physics = {"isolated_hinge": ds}
    sensitivity = ""
    if (
        door
        and (source / "动力学.json").exists()
        and source.joinpath("无机身.json").is_file()
    ):
        housed = read(source / "动力学.json")
        physics["with_fixed_housing"] = housed
        drift = [
            abs(next(t for t in r["tests"] if t["variant"] == "no_hand")["achieved"])
            for r in housed
        ]
        sensitivity = f"加入机身代理的空载对照最大转动 {max(drift):g}°。"
    (folder / "动力学.json").write_text(
        json.dumps(physics, ensure_ascii=False, indent=1)
    )
    assert [(s["start"] + 20, s["end"]) for s in ds] == [
        (r["start"], r["end"]) for r in a["after"]["rows"]
    ]
    vals = []
    for l, s in zip(labels, ds):
        obs, free, base = [
            next(t for t in s["tests"] if t["variant"] == v and t["friction"] == 0.65)
            for v in ["after", "no_hand", "before"]
        ]
        vals.append(f"{l} {obs['achieved']:g}°（原轨迹 {obs['requested']:g}°）")
    verdict = (
        "这条回放还不能作为人手独立拉开门的成功样本。"
        if door
        else "两档受测摩擦下盖片均朝目标方向运动。"
    )
    info["surfaceReview"] = {
        "label": label,
        "guide": guide,
        "marks": sorted(marks, key=lambda v: v[1]),
        "metrics": metrics,
        "geometry": geo,
        "warning": "独立无驱动铰链试验，"
        + "，".join(vals)
        + "。"
        + verdict
        + sensitivity
        + "固定基座的独立铰链使用估计质量、阻力及手部碰撞代理，每个阶段单独起算。",
        "results": rel(folder / "动力学.json"),
    }
    return key, info


if __name__ == "__main__":
    probes = Path(sys.argv[1])
    base = read(MEDIA / "配对核验.json")
    with ThreadPoolExecutor(3) as ex:
        results = dict(
            ex.map(lambda r: deliver(r, probes), [r for r in base if r["key"] in TASKS])
        )
    assert len(results) == len(TASKS)
    index = OUT / "索引.json"
    tmp = index.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    tmp.replace(index)
    write_page(base)
